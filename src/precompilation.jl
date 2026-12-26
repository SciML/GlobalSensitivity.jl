# Precompilation workload for GlobalSensitivity.jl
# This file precompiles common code paths to improve TTFX (Time To First X)

import PrecompileTools: @compile_workload, @setup_workload

@setup_workload begin
    # Minimal test function (Ishigami-like)
    function _precompile_f(X)
        sin(X[1]) + 7.0 * sin(X[2])^2 + 0.1 * X[3]^4 * sin(X[1])
    end

    # Small parameter range for precompilation (use Float64 explicitly,
    # matching the documented Vector{Vector{Float64}} interface)
    _precompile_lb = [-3.14159, -3.14159, -3.14159]
    _precompile_ub = [3.14159, 3.14159, 3.14159]
    _precompile_p_range = [[_precompile_lb[i], _precompile_ub[i]] for i in 1:3]

    @compile_workload begin
        # Precompile Sobol method (most common, covers both p_range and A/B paths)
        _sobol_result = gsa(
            _precompile_f, Sobol(order = [0, 1]), _precompile_p_range; samples = 64
        )

        # Precompile Morris method
        _morris_result = gsa(
            _precompile_f,
            Morris(num_trajectory = 4, total_num_trajectory = 8, p_steps = fill(10, 3)),
            _precompile_p_range
        )

        # Precompile RegressionGSA method (covers both p_range and matrix-based APIs)
        _reg_result = gsa(
            _precompile_f, RegressionGSA(), _precompile_p_range; samples = 64
        )

        # Precompile eFAST method (requires more samples based on num_harmonics)
        _efast_result = gsa(
            _precompile_f, eFAST(num_harmonics = 4),
            _precompile_p_range; samples = 100
        )

        # Precompile EASI method (covers both p_range and matrix-based APIs)
        _easi_result = gsa(
            _precompile_f, EASI(), _precompile_p_range; samples = 64
        )
    end
end
