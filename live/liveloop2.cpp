// Live decision loop on the headset with on-device localisation (onloc.hpp). For each recorded clip, sampled frames
// "arrive" at their recorded cadence (0.75 s apart); the loop always takes the latest frame that has arrived and drops
// older ones, decodes it, runs the full OCR pipeline on the CPU (detector, line boxes, recogniser, decoding, gate level,
// date rules, crop), and, when the rule needs a read, encodes the 2x crop and sends it to the persistent llama-server
// (GPU) asynchronously, so localisation of the next frame overlaps with the read. Nothing comes from the offline
// pipeline: the plan file only lists each clip's frames.
//
//   liveloop2 DET REC DICT PLAN FRAME_DIR RULE PREFIX SUFFIX PORT THREADS [CADENCE_MS=750] [BUDGET=7]
// RULE: xcheck   VLM read only on frames with an OCR date; answer when the VLM's date equals the OCR date
//       gated    VLM read only on frames with a date-like or digit line; answer when a valid date (or "no date") is read twice
//       ocrfirst OCR repeat (first OCR date seen on 2 frames) races the cross-check: every frame with an OCR date
//                is sent to the VLM as in xcheck, and the clip ends at whichever rule answers first (a read in flight
//                when OCR answers is not cancelled; it finishes before the next clip)
//       ocrdelay delayed VLM fallback: OCR repeat alone for the first OCR_DELAY examined frames (default 2); after
//                that the VLM cross-checks the most recent unread frame with an OCR date (one read at a time), and,
//                when the frames run out, the last unread OCR-dated frame; answers at whichever rule agrees first
//       ocronly  no VLM; decides three OCR-only rules on the same frames: ocr2 (first OCR date seen on 2 frames),
//                conf2_99 (2 frames, line confidence >= 0.99) and conf3_80 (3 frames, confidence >= 0.80)
// Live mode (LIVE_DIR set): one trial on frames the capture app is writing to LIVE_DIR (fNNN.jpg, renamed into place
// when complete; frames.tsv appears when the recording ends). The loop starts when f000.jpg appears, always takes
// the newest complete frame, and writes "LIVE_SEQ ANSWER" to LIVE_ANSWER when it decides or abstains. The clip id is
// LIVE_TRIAL; PLAN and FRAMES are used only for the warm-up frame.
// PLAN: "C clip n" then n lines "F frame ..." (other fields ignored). Output: one TSV row per clip and rule, and one
// '#' row per examined frame and per finished read, and one '#' row with the wall-clock start of each clip.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "onloc.hpp"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <future>
#include <sstream>
#include <thread>
#include <dirent.h>
#include <cstring>
#include <sys/stat.h>

using onloc::clk;
static double ms_since(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
static std::string slurp(const std::string &p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }

static std::string b64(const std::string &in) {
    static const char *t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out; out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        unsigned v = (unsigned char) in[i] << 16 | (unsigned char) in[i + 1] << 8 | (unsigned char) in[i + 2];
        out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63]; out += t[v & 63];
    }
    if (i + 1 == in.size()) { unsigned v = (unsigned char) in[i] << 16; out += t[v >> 18]; out += t[(v >> 12) & 63]; out += "=="; }
    else if (i + 2 == in.size()) { unsigned v = (unsigned char) in[i] << 16 | (unsigned char) in[i + 1] << 8;
        out += t[v >> 18]; out += t[(v >> 12) & 63]; out += t[(v >> 6) & 63]; out += '='; }
    return out;
}

static std::string post(int port, const std::string &body) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(s, (sockaddr *) &a, sizeof a) < 0) { close(s); return ""; }
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
                      + std::to_string(body.size()) + "\r\n\r\n" + body;
    for (size_t o = 0; o < req.size();) { ssize_t n = send(s, req.data() + o, req.size() - o, 0); if (n <= 0) break; o += n; }
    std::string resp; char buf[8192]; ssize_t n;
    while ((n = recv(s, buf, sizeof buf, 0)) > 0) resp.append(buf, n);
    close(s); return resp;
}
static std::string parse_vlm(const std::string &resp) {
    static const std::regex r("reads (\\d{4}|\\?{4})-(\\d{2}|\\?\\?)-(\\d{2}|\\?\\?)");
    std::smatch m;
    if (std::regex_search(resp, m, r)) return m[1].str() + "-" + m[2].str() + "-" + m[3].str();
    return "NONE";
}
static bool valid(const std::string &t) {   // calendar check of the gated rule; unknown fields allowed
    if (t == "NONE") return true;
    int y = t.substr(0, 4) == "????" ? 2000 : std::stoi(t.substr(0, 4));
    std::string ms = t.substr(5, 2), ds = t.substr(8, 2);
    int m = ms == "??" ? -1 : std::stoi(ms), d = ds == "??" ? -1 : std::stoi(ds);
    if (m != -1 && (m < 1 || m > 12)) return false;
    if (d != -1) {
        int last = 31;
        if (m != -1) { static const int L[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            last = L[m - 1] + (m == 2 && ((y % 4 == 0 && y % 100) || y % 400 == 0)); }
        if (d < 1 || d > last) return false;
    }
    return true;
}

struct Clip { std::string id; std::vector<std::string> frames; };
static int newest_live(const std::string &dir) {    // highest NNN of a complete fNNN.jpg, or -1
    int best = -1; DIR *d = opendir(dir.c_str()); if (!d) return -1;
    while (dirent *e = readdir(d)) { int k; char tail[8];
        if (sscanf(e->d_name, "f%3d.%7s", &k, tail) == 2 && std::string(tail) == "jpg" && strlen(e->d_name) == 8) best = std::max(best, k); }
    closedir(d); return best;
}
static bool exists(const std::string &p) { struct stat st; return stat(p.c_str(), &st) == 0; }
static long long epoch_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count(); }
struct OcrRule { const char *name; int k; float tau; };

int main(int argc, char **argv) {
    if (argc < 11) { fprintf(stderr, "usage: liveloop2 DET REC DICT PLAN FRAMES RULE PREFIX SUFFIX PORT THREADS [CADENCE_MS] [BUDGET]\n"); return 2; }
    std::string rule = argv[6], prefix = slurp(argv[7]), suffix = slurp(argv[8]), fdir = argv[5];
    int port = atoi(argv[9]), threads = atoi(argv[10]);
    double cadence = argc > 11 ? atof(argv[11]) : 750.0; int budget = argc > 12 ? atoi(argv[12]) : 7;
    std::vector<Clip> clips;
    { std::ifstream in(argv[4]); std::string line;
      while (std::getline(in, line)) { std::istringstream ss(line); std::string tag; ss >> tag;
          if (tag == "C") { Clip c; int n; ss >> c.id >> n; clips.push_back(c); }
          else if (tag == "F") { std::string f; ss >> f; clips.back().frames.push_back(f); } } }
    onloc::Pipeline pl(argv[1], argv[2], argv[3], threads);
    { int iw, ih, ch; unsigned char *img = stbi_load((fdir + "/" + clips[0].frames[0]).c_str(), &iw, &ih, &ch, 3); pl.run(img, iw, ih, false); stbi_image_free(img); }   // warm-up
    const char *live_dir = getenv("LIVE_DIR"); std::string ldir = live_dir ? live_dir : "";
    if (live_dir) { clips.assign(1, Clip{getenv("LIVE_TRIAL") ? getenv("LIVE_TRIAL") : "live", {}}); }
    const bool ofirst = rule == "ocrfirst" || rule == "ocrdelay";
    const int delay = rule == "ocrdelay" ? (getenv("OCR_DELAY") ? atoi(getenv("OCR_DELAY")) : 2) : 0;
    const std::vector<OcrRule> ocr_rules = {{"ocr2", 2, 0.f}, {"conf2_99", 2, 0.99f}, {"conf3_80", 3, 0.80f}};
    struct VR { std::string date; double dur; clk::time_point done; };
    auto vlm = [&](std::string jpeg) {
        auto t0 = clk::now();
        std::string resp = post(port, prefix + b64(jpeg) + suffix);
        return VR{parse_vlm(resp), ms_since(t0), clk::now()};
    };
    printf("clip\trule\tanswer\tdecision_ms\texamined\tvlm_calls\tlast_frame_idx\n");
    for (auto &c : clips) {
        if (live_dir) {                                   // wait up to 60 s for the first frame of the trial
            auto w0 = clk::now();
            while (newest_live(ldir) < 0 && ms_since(w0) < 60000) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            if (newest_live(ldir) < 0) { fprintf(stderr, "no frame in %s\n", ldir.c_str()); return 1; }
        }
        int n = live_dir ? 1000 : (int) c.frames.size(), last = -1, examined = 0, calls = 0;
        std::vector<std::string> fdate(n), flevel(n);
        std::map<std::string, int> seen; std::string answer = "ABSTAIN";
        std::vector<std::map<std::string, int>> oseen(ocr_rules.size());
        std::vector<std::string> oans(ocr_rules.size(), "ABSTAIN"); std::vector<double> odec(ocr_rules.size(), -1); std::vector<int> oex(ocr_rules.size(), 0);
        std::future<VR> pend; int pend_idx = -1;
        std::map<std::string, int> rseen; std::string cand_jpeg, src = "none"; int cand_idx = -1, launched = 0;
        auto t0 = clk::now(); double decided = -1;
        if (live_dir) {   // trial time starts when f000.jpg was written, not when the loop noticed it
            struct stat st0; if (stat((ldir + "/f000.jpg").c_str(), &st0) == 0) {
                long long mt = (long long) st0.st_mtim.tv_sec * 1000 + st0.st_mtim.tv_nsec / 1000000, lag = epoch_ms() - mt;
                if (lag > 0 && lag < 60000) t0 -= std::chrono::milliseconds(lag);
                printf("#\t%s\t%s\tfirst_frame_lag_ms\t%lld\n", c.id.c_str(), rule.c_str(), lag); } }
        printf("#\t%s\t%s\tstart_epoch_ms\t%lld\n", c.id.c_str(), rule.c_str(),
               epoch_ms() - (long long) std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count());

        auto settle = [&](int idx, const std::string &v) {
            if (rule == "xcheck" || ofirst) { if (v != "NONE" && v == fdate[idx]) return v; }
            else if (rule == "gated") { if (valid(v) && ++seen[v] == 2) return v; }
            return std::string();
        };
        auto finish_pending = [&]() {
            if (!pend.valid()) return false;
            auto r = pend.get(); calls++; std::string a = settle(pend_idx, r.date);
            double at = std::chrono::duration<double, std::milli>(r.done - t0).count();
            printf("#\t%s\t%s\t%d\t%.0f\tvlm\t%.0f\t%s\n", c.id.c_str(), rule.c_str(), pend_idx, at, r.dur, r.date.c_str());
            if (!a.empty()) { answer = a; decided = at; src = "vlm"; return true; }
            return false;
        };
        auto launch = [&](std::string jpeg, int idx) { pend = std::async(std::launch::async, vlm, std::move(jpeg)); pend_idx = idx; launched++; };
        auto drain = [&]() {   // end of the clip's frames: finish the read in flight; OCR-first rules read a last unread candidate
            if (finish_pending()) return;
            if (ofirst && cand_idx >= 0) { launch(std::move(cand_jpeg), cand_idx); cand_idx = -1; finish_pending(); }
        };
        auto all_ocr_decided = [&]() { for (auto d : odec) if (d < 0) return false; return true; };
        while (true) {
            if (examined >= budget) { drain(); break; }
            if (pend.valid() && pend.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                if (finish_pending()) break;
            double now = ms_since(t0);
            int arrived = live_dir ? std::min(n - 1, newest_live(ldir)) : std::min(n - 1, (int) std::floor(now / cadence));
            if (arrived <= last) {
                bool over = live_dir ? exists(ldir + "/frames.tsv") && newest_live(ldir) <= last : last == n - 1;
                if (over) { drain(); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue;
            }
            int j = arrived; last = j; examined++;
            auto ts = clk::now();
            char fn[16]; snprintf(fn, sizeof fn, "f%03d.jpg", j);
            std::string path = live_dir ? ldir + "/" + fn : fdir + "/" + c.frames[j];
            int iw, ih, ch; unsigned char *img = stbi_load(path.c_str(), &iw, &ih, &ch, 3);
            if (!img) { fprintf(stderr, "cannot read %s\n", path.c_str()); continue; }
            auto R = pl.run(img, iw, ih, false);
            fdate[j] = R.date; flevel[j] = R.level;
            bool need = (rule == "xcheck" || ofirst) ? R.date != "NONE" : rule == "gated" ? (R.level == "date" || R.level == "digits") : false;
            std::string jpeg; if (need) jpeg = onloc::crop_x2_jpeg(img, iw, R.crop);
            stbi_image_free(img);
            double tocr = ms_since(ts);
            printf("#\t%s\t%s\t%d\t%.0f\tocr\t%.0f\t%s\t%s\t%.3f\t%zu\t%.0f\t%.0f\t%.0f\t%d,%d,%d,%d\n", c.id.c_str(), rule.c_str(), j, ms_since(t0), tocr,
                   R.level.c_str(), R.date.c_str(), R.conf, R.lines.size(), R.t_det, R.t_rec, R.t_post, R.crop[0], R.crop[1], R.crop[2], R.crop[3]);
            if (ofirst) {
                if (pend.valid() && pend.wait_for(std::chrono::seconds(0)) == std::future_status::ready && finish_pending()) break;
                if (R.date != "NONE" && ++rseen[R.date] == 2) { answer = R.date; decided = ms_since(t0); src = "ocr"; break; }
                if (finish_pending()) break;                              // wait for the read in flight, as xcheck does
                if (need) { cand_jpeg = std::move(jpeg); cand_idx = j; }
                if (cand_idx >= 0 && examined > delay) { launch(std::move(cand_jpeg), cand_idx); cand_idx = -1; }
                continue;
            }
            if (finish_pending()) break;                                  // the earlier frame's read decides first
            if (rule == "ocronly") {
                for (size_t k = 0; k < ocr_rules.size(); k++)
                    if (odec[k] < 0 && R.date != "NONE" && R.conf >= ocr_rules[k].tau && ++oseen[k][R.date] == ocr_rules[k].k) { oans[k] = R.date; odec[k] = ms_since(t0); oex[k] = examined; }
                if (all_ocr_decided()) break;
            } else if (need) launch(std::move(jpeg), j);
        }
        double end = ms_since(t0);
        if (rule == "ocronly") {
            for (size_t k = 0; k < ocr_rules.size(); k++)
                printf("%s\t%s\t%s\t%.0f\t%d\t%d\t%d\n", c.id.c_str(), ocr_rules[k].name, oans[k].c_str(), odec[k] < 0 ? end : odec[k], odec[k] < 0 ? examined : oex[k], 0, last);
        } else {
            if (decided < 0) decided = end;
            printf("%s\t%s\t%s\t%.0f\t%d\t%d\t%d\n", c.id.c_str(), rule.c_str(), answer.c_str(), decided, examined, calls, last);
            printf("#\t%s\t%s\tsource\t%s\tlaunched\t%d\n", c.id.c_str(), rule.c_str(), src.c_str(), launched);
        }
        if (live_dir && getenv("LIVE_ANSWER")) {
            std::string ans = rule == "ocronly" ? oans[0] : answer;
            std::string tmp = std::string(getenv("LIVE_ANSWER")) + ".tmp";
            FILE *af = fopen(tmp.c_str(), "w");
            if (af) { fprintf(af, "%s %s\n", getenv("LIVE_SEQ") ? getenv("LIVE_SEQ") : "0", ans.c_str()); fclose(af); rename(tmp.c_str(), getenv("LIVE_ANSWER")); }
            printf("#\t%s\t%s\tanswer_written_epoch_ms\t%lld\n", c.id.c_str(), rule.c_str(), epoch_ms());
        }
        fflush(stdout);
        if (pend.valid()) pend.wait();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return 0;
}
