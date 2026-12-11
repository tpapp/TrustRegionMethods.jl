module TrustRegionMethodsStaticArraysExt

import TrustRegionMethods: _default_AD_backend
using StaticArrays: SizedVector
using DifferentiationInterface: AutoForwardDiff

_default_AD_backend(x::SizedVector) = AutoForwardDiff()

end
