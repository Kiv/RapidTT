// Drive the production carry state with a recorded trunk route trace. No card
// access. Class zero soaks up unused addresses, so changing the split does
// not recompile the program. All KV loans and idle chunk places are open.
#define SIZES 37,512,24576,0,0,32,0
#define NN_POST 8
#include "../../tests/carry_state.cpp"

extern "C" int replay_trace(const uint8_t* kind, const uint32_t* sizes_by_class, uint32_t rows,
                            uint32_t width, const uint16_t* routes, uint8_t* missed) {
    if (width < 1 || width > 32 || rows % width) return 1;
    uint32_t bounds[2*(kinds+1)] = {};
    bounds[kinds] = State::RING;
    for (int i = kinds-1; i >= 1; --i) {
        if (bounds[i+1] < sizes_by_class[i-1]) return 2;
        bounds[i] = bounds[i+1]-sizes_by_class[i-1];
    }
    std::vector<uint8_t> here(State::ALL, 0), till(State::PLACES, State::ALWAYS);
    auto* s = static_cast<State*>(make(here.data(), nullptr, kind, bounds, till.data()));
    for (uint32_t start=0; start<rows; start+=width) {
        for (uint32_t layer=0; layer<36; ++layer) {
            uint32_t n=0, ids[320], at[320], ex[5], dropped[5], positions[320];
            uint8_t come[320], seen[512]={};
            for (uint32_t row=start; row<start+width; ++row) {
                for (uint32_t j=0; j<10; ++j) {
                    const uint32_t index = (row*36+layer)*10+j, e = routes[index];
                    if (e >= 512) {
                        drop(s);
                        return 3;
                    }
                    if (!seen[e]++) {
                        positions[n] = index;
                        ids[n++] = layer*512+e;
                    }
                }
            }
            if (step(*s, layer, ids, n, come, at, ex, dropped) == carry::NOBODY) {
                drop(s);
                return 4;
            }
            for (uint32_t i=0; i<n; ++i) missed[positions[i]]=come[i];
            s->told.clear();
        }
    }
    drop(s);
    return 0;
}
