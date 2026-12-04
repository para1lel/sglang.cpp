#pragma once

#include <cute/tensor.hpp>
#include "sglang/ops/detail/retained_sparse/kernel.cuh"

namespace sglang::deepseek_v41::retained_sparse::core {

using QueryScoreLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_INTER_Atom<bf16>{},
                        cute::Shape<cute::_64, cute::_64>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using KeyLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::_128, cute::_256>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using ValueLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_MN_SW128_Atom<bf16>{},
                        cute::Shape<cute::_512, cute::_64>{}, cute::Step<cute::_2, cute::_1>{}),
    cute::Shape<cute::_1, cute::_1>{}));
using DecodeLayout = decltype(cute::coalesce(
    cute::tile_to_shape(cute::UMMA::Layout_K_SW128_Atom<bf16>{},
                        cute::Shape<cute::_64, cute::_512>{}, cute::Step<cute::_1, cute::_2>{}),
    cute::Shape<cute::_1, cute::_1>{}));

}
