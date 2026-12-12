// SPDX-License-Identifier: Apache-2.0
#include "ish_series.hpp"
#include <cassert>
#include <random>

using IDs = std::vector<int64_t>;
using ish::Series;

static IDs records(int start, int step, int width, bool categories) {
    IDs ids;
    for (int i=0; i<90; ++i) {
        std::string n = std::to_string(start+i*step);
        while (int(n.size()) < width) n.insert(n.begin(), '0');
        ids.push_back(101);
        for (char c : n) ids.push_back(15+c-'0');
        ids.insert(ids.end(), {102,103,104,105,106,107,108,109});
        if (categories) {
            ids.push_back(120 + i%3);
            ids.push_back(150 + i%5);
        }
    }
    return ids;
}

static void continuations(const IDs& ids) {
    for (int end=201; end<=490; ++end) {
        for (int cap : {8, 31, 32, 127, 256}) {
            const auto draft = Series::propose(IDs(ids.begin(), ids.begin()+end), cap);
            assert(int(draft.size()) == cap);
            assert(std::equal(draft.begin(), draft.end(), ids.begin()+end-1));
        }
    }
}

static void reject() {
    auto a = records(68,1,0,false);
    a.resize(30*11);
    assert(a.back() == 109);
    a.push_back(101);
    a.push_back(17);  // 98 is next, but the verified prefix starts with a 2.
    assert(Series::propose(a,32).empty());
    a.pop_back();
    a.push_back(230);
    assert(Series::propose(a,32).empty());
    assert(Series::propose({},128).empty());
    assert(Series::propose(IDs(64,15),128).empty());
    assert(Series::propose(IDs(64,100),7).empty());
    assert(Series::propose(IDs(64,100),4097).empty());
}

static void adversarial() {
    std::mt19937 rng(4321);
    auto a = records(68,2,0,true);
    for (int k=0; k<2500; ++k) {
        auto source = a;
        source.resize(1+rng()%source.size());
        for (size_t i=0; i<rng()%9; ++i) source[rng()%source.size()] = 15 + rng()%101;
        const int limit = 8 + rng()%4089;
        const auto draft = Series::propose(source,limit);
        assert(int(draft.size()) <= limit);
        assert(draft.empty() || draft.front() == source.back());
    }
}

int main() {
    continuations(records(68,1,0,false));    // carry through 99
    continuations(records(131,-1,0,false));  // natural-width decrease
    continuations(records(68,1,4,false));     // zero-padded column
    continuations(records(68,3,0,true));     // independent cycles
    reject();
    adversarial();
}
