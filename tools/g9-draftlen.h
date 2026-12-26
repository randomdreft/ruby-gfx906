// g9-draftlen.h: how many drafts a verify pass takes (GlimmerEngine, g9-server-glimmer.inc). No GPU, no model: tested on the
// CPU in tests/test_draftlen.cpp.
//
// A verify pass costs a fixed part (the weights are read once for up to `group` columns) plus a part for every column, and a
// draft is kept only if every draft before it was. Verifying 15 drafts to keep 3 pays for 12 columns that gave nothing. So the
// number of drafts is chosen per pass: draft k of a chat is worth P_k, the chance that it and all before it are kept, and it
// goes into the pass while that is more than the time its column costs, counted in tokens at the rate the engine reaches
// (lambda, tokens a ms). Maximising  sum P_k - lambda x ms(columns)  every pass maximises tokens per ms in the long run
// (Dinkelbach's rule for a ratio of sums), for one chat or for the columns of several chats in one pass.
// It only picks drafts: every token is still drawn from the target's own logits, so the reply is plain decoding's.
//
//   PassCost   ms of a pass by its columns: measured (a running mean a column count), else from the nearest measured counts
//   Calib      the chance that a draft is kept given the ones before it were, by the drafter's own confidence: measured
//   Rate       lambda: tokens and ms of the recent passes
//   Worth      whether drafting pays its own time at all (the drafter's pass is not free), with a probe now and then
//   pick       the drafts of each chat for one pass
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace g9draft {

class PassCost {
public:
    static constexpr int MAXC = 128;
    // the prior: a ms for every started launch of `group` columns, b ms a column
    PassCost(double a = 20.0, double b = 3.0, int group = 16) : a_(a), b_(b), group_(std::max(1, group)) {}
    int group() const { return group_; }
    // ctx: the pass's context, the sum over its columns of the tokens (in thousands) their chat held. A column's attention
    // reads its chat's whole cache in the global layers, so a pass costs ms(cols) + ctx_ms(ctx): the table holds the pass
    // at an empty context, and k_ (ms a column for every 1000 tokens it sees) is learned from what the table does not explain.
    void seen(int cols, double ms, double ctx = 0.0) {
        if (cols < 1 || cols > MAXC || !(ms > 0.0)) return;
        if (!(ctx >= 0.0)) ctx = 0.0;
        if (n_[cols] >= 3) ms = std::min(ms, 1.5 * (t_[cols] + k_ * ctx));   // a pass that waited for something else
        {   // k: the slope of ms over ctx within each column count, pooled over the counts (fading sums)
            Reg & g = reg_[cols];
            g.n = g.n * RDECAY + 1.0; g.x = g.x * RDECAY + ctx; g.y = g.y * RDECAY + ms; g.xx = g.xx * RDECAY + ctx * ctx; g.xy = g.xy * RDECAY + ctx * ms;
            double num = 0.0, den = 0.0;
            for (int c = 1; c <= MAXC; ++c) {
                const Reg & r = reg_[c];
                if (r.n < 4.0) continue;
                num += r.xy - r.x * r.y / r.n;
                den += r.xx - r.x * r.x / r.n;
            }
            if (den > 25.0) k_ = std::max(0.0, std::min(KMAX, num / den));   // contexts that differ by a few thousand tokens at least
        }
        ms = std::max(0.25 * ms, ms - k_ * ctx);
        double & t = t_[cols];
        int & n = n_[cols];
        if (n == 0) t = ms;
        else {
            if (n >= 3) ms = std::min(ms, 1.5 * t);   // a pass that waited for something else (a graph's capture, another process)
            t += (ms - t) * (n < 8 ? 1.0 / (n + 1) : 0.125);
        }
        ++n;
        fit();
    }
    // ms of a pass of cols columns (>= 1), never less than a narrower one's
    double ms(int cols) const {
        cols = std::max(1, std::min(MAXC, cols));
        double best = 0.0;
        for (int c = 1; c <= cols; ++c) best = std::max(best, est(c));
        return best;
    }
    // ms a pass costs more for its context (the sum over its columns, thousands of tokens)
    double ctx_ms(double ctx) const { return ctx > 0.0 ? k_ * ctx : 0.0; }
    double k() const { return k_; }
    bool measured(int cols) const { return cols >= 1 && cols <= MAXC && n_[cols] > 0; }
    double a() const { return a_; }
    double b() const { return b_; }
private:
    int launches(int c) const { return (c + group_ - 1) / group_; }
    double est(int c) const {
        if (n_[c] > 0) return t_[c];
        int lo = 0, hi = 0;
        for (int k = c - 1; k >= 1 && !lo; --k) if (n_[k] > 0) lo = k;
        for (int k = c + 1; k <= MAXC && !hi; ++k) if (n_[k] > 0) hi = k;
        const double dl = lo ? t_[lo] + b_ * (c - lo) + a_ * (launches(c) - launches(lo)) : 0.0;
        const double dh = hi ? t_[hi] - b_ * (hi - c) - a_ * (launches(hi) - launches(c)) : 0.0;
        if (lo && hi) return launches(lo) == launches(hi) ? t_[lo] + (t_[hi] - t_[lo]) * (c - lo) / (hi - lo) : (hi - c < c - lo ? dh : dl);
        if (lo) return dl;
        if (hi) return std::max(dh, 0.25 * t_[hi]);
        return a_ * launches(c) + b_ * c;
    }
    // a and b from the widest pair of measured counts inside the first launch
    void fit() {
        int lo = 0, hi = 0;
        for (int c = 1; c <= group_ && c <= MAXC; ++c) if (n_[c] > 0) { if (!lo) lo = c; hi = c; }
        if (!lo || hi - lo < 2) return;
        const double b = (t_[hi] - t_[lo]) / (hi - lo);
        if (!(b > 0.0)) return;
        b_ = b;
        a_ = std::max(0.0, t_[lo] - b * lo);
    }
    static constexpr double KMAX = 2.0, RDECAY = 0.99;
    struct Reg { double n = 0, x = 0, y = 0, xx = 0, xy = 0; };
    Reg reg_[MAXC + 1];
    double a_, b_, k_ = 0.0;
    int group_;
    double t_[MAXC + 1] = {};
    int n_[MAXC + 1] = {};
};

class Calib {
public:
    static constexpr int NB = 20;
    // the chance that a draft of this confidence is kept (given the ones before it were)
    double p(float conf) const {
        const int b = bucket(conf);
        const double prior = std::min(1.0, std::max(0.0, (double) conf));
        return (hit_[b] + PRIOR * prior) / (n_[b] + PRIOR);
    }
    void seen(float conf, bool kept) {
        const int b = bucket(conf);
        hit_[b] = hit_[b] * DECAY + (kept ? 1.0 : 0.0);
        n_[b] = n_[b] * DECAY + 1.0;
    }
    double samples() const { double s = 0; for (double x : n_) s += x; return s; }
private:
    static constexpr double PRIOR = 4.0, DECAY = 0.995;
    static int bucket(float conf) {
        if (!(conf > 0.0f)) return 0;
        return std::min(NB - 1, (int) (conf * NB));
    }
    double hit_[NB] = {}, n_[NB] = {};
};

class Rate {
public:
    void seen(double tokens, double ms) { tok_ = tok_ * DECAY + tokens; ms_ = ms_ * DECAY + ms; }
    // tokens a ms, at least `floor` (what plain decoding gives: it is always there)
    double lambda(double floor) const { return ms_ > 0.0 ? std::max(floor, tok_ / ms_) : floor; }
    double raw() const { return ms_ > 0.0 ? tok_ / ms_ : 0.0; }
private:
    static constexpr double DECAY = 0.9;
    double tok_ = 0.0, ms_ = 0.0;
};

// Does the drafter's own pass pay? value: what a drafted pass gave above a plain one, in tokens (kept drafts minus lambda x the
// extra columns' ms). While its running mean is below lambda x the draft's ms the chat decodes plainly, and drafts again after
// 2, 4 .. 16 plain passes (text changes: prose, then code).
class Worth {
public:
    bool draft() {
        if (wait_ > 0) { --wait_; return false; }
        return true;
    }
    void seen(double value, double draft_cost) {
        v_ = n_ == 0 ? value : v_ + (value - v_) * 0.3;
        ++n_;
        if (n_ >= 3 && v_ < draft_cost) { back_ = std::min(back_ ? back_ * 2 : 2, 16); wait_ = back_; }
        else if (v_ >= draft_cost) back_ = 0;
    }
    void reset() { v_ = 0; n_ = 0; wait_ = 0; back_ = 0; }
    double value() const { return v_; }
    int waiting() const { return wait_; }
private:
    double v_ = 0.0;
    int n_ = 0, wait_ = 0, back_ = 0;
};

// One chat's offer for a pass: nd drafts, P[k] the chance that drafts 0 .. k are all kept (not increasing in k)
// col_ms: what a column of this chat costs above PassCost::ms's (its context: PassCost::ctx_ms of the chat's tokens)
struct Offer { const double * P = nullptr; int nd = 0; double col_ms = 0.0; };

// The drafts each chat gets in one pass: take[i] of offer i's (the first ones). The pass has base columns already (one a
// chat: its pending token) and at most max_cols. Drafts go in by falling worth (P less lambda x the chat's own column cost),
// and the best total of  sum worth - lambda x (ms(columns) - ms(base))  over all prefixes of that order wins, so a draft that
// starts another launch only goes in when the ones behind it pay for it. Returns that total.
inline double pick(const std::vector<Offer> & offers, int base, int max_cols, const PassCost & cost, double lambda, std::vector<int> & take) {
    take.assign(offers.size(), 0);
    std::vector<int> cur(offers.size(), 0), best = cur;
    const double c0 = cost.ms(base);
    double sum = 0.0, best_v = 0.0;
    for (int cols = base; cols < max_cols;) {
        int bi = -1;
        double bp = 0.0;
        for (size_t i = 0; i < offers.size(); ++i) {
            if (cur[i] >= offers[i].nd) continue;
            const double w = offers[i].P[cur[i]] - lambda * offers[i].col_ms;
            if (w > bp) { bp = w; bi = (int) i; }
        }
        if (bi < 0) break;
        ++cur[(size_t) bi]; ++cols;
        sum += bp;
        const double v = sum - lambda * (cost.ms(cols) - c0);
        if (v > best_v) { best_v = v; best = cur; }
    }
    take = best;
    return best_v;
}

// P[k] from the drafter's confidences: the product of the calibrated chances
inline void chain(const Calib & cal, const float * conf, int nd, double * P) {
    double p = 1.0;
    for (int k = 0; k < nd; ++k) { p *= cal.p(conf[k]); P[k] = p; }
}

} // namespace g9draft
