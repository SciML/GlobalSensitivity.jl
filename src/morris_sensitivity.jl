"""

    Morris(; p_steps::Array{Int, 1} = Int[], relative_scale::Bool = false,
                num_trajectory::Int = 10,
                total_num_trajectory::Int = 5 * num_trajectory, len_design_mat::Int = 10)

# Keywords

- `p_steps::Vector{Int} = Int[]`: step sizes ``\\Delta`` in each direction.
- `relative_scale::Bool = false`: scale elementary effects for parameter ranges other than
  `[0, 1]`.
- `num_trajectory::Int = 10`: number of trajectories retained for the estimate.
- `total_num_trajectory::Int = 5 * num_trajectory`: number of candidate trajectories.
- `len_design_mat::Int = 10`: number of points in each design matrix.

## Method Details

The Morris method also known as Morris’s OAT method where OAT stands for
One At a Time can be described in the following steps:

We calculate local sensitivity measures known as “elementary effects”,
which are calculated by measuring the perturbation in the output of the
model on changing one parameter.

```math
EE_i = \\frac{f(x_1,x_2,..x_i+ \\Delta,..x_k) - y}{\\Delta}
```

These are evaluated at various points in the input chosen such that a wide
“spread” of the parameter space is explored and considered in the analysis,
to provide an approximate global importance measure. The mean and variance of
these elementary effects is computed. A high value of the mean implies that
a parameter is important, a high variance implies that its effects are
non-linear or the result of interactions with other inputs. This method
does not evaluate separately the contribution from the
interaction and the contribution of the parameters individually and gives the
effects for each parameter which takes into consideration all the interactions and its
individual contribution.

## API

    gsa(f, method::Morris, p_range::AbstractVector; batch = false,
             rng::AbstractRNG = Random.default_rng(), kwargs...)

### Example

Morris method on Ishigami function

```julia
using GlobalSensitivity

function ishi(X)
    A = 7
    B = 0.1
    sin(X[1]) + A * sin(X[2])^2 + B * X[3]^4 * sin(X[1])
end

lb = -ones(4) * π
ub = ones(4) * π

m = gsa(ishi, Morris(num_trajectory = 500000), [[lb[i], ub[i]] for i in 1:4])
```
"""
struct Morris <: GSAMethod
    p_steps::Array{Int, 1}
    relative_scale::Bool
    num_trajectory::Int
    total_num_trajectory::Int
    len_design_mat::Int
end

function Morris(;
        p_steps::Array{Int, 1} = Int[], relative_scale::Bool = false,
        num_trajectory::Int = 10,
        total_num_trajectory::Int = 5 * num_trajectory, len_design_mat::Int = 10
    )
    return Morris(p_steps, relative_scale, num_trajectory, total_num_trajectory, len_design_mat)
end

struct MatSpread{T1, T2}
    mat::T1
    spread::T2
end

struct MorrisResult{T1, T2}
    means::T1
    means_star::T1
    variances::T1
    elementary_effects::T2
end

function generate_design_matrix!(mat, grids, p_steps, rng, indices, all_idxs)
    for i in eachindex(p_steps)
        indices[i] = rand(rng, 1:p_steps[i])
    end
    for i in axes(mat, 2)
        j = rand(rng, 1:length(grids))
        indices[j] += (rand(rng) < 0.5 ? -1 : 1)
        if indices[j] > p_steps[j]
            indices[j] -= 2
        elseif indices[j] < 1.0
            indices[j] += 2
        end
        for u in axes(mat, 1)
            all_idxs[u, i] = indices[u]
        end
    end

    for i in axes(mat, 2), u in axes(mat, 1)
        mat[u, i] = grids[u][all_idxs[u, i]]
    end
    return mat
end

function calculate_spread(matrix, squared_steps)
    spread = 0.0
    for i in 2:size(matrix, 2)
        for u in axes(matrix, 1)
            squared_steps[u] = abs2(matrix[u, i] - matrix[u, i - 1])
        end
        spread += sqrt(sum(squared_steps))
    end
    return spread
end

function sample_matrices(
        p_range, p_steps, rng; num_trajectory = 10,
        total_num_trajectory = 5 * num_trajectory, len_design_mat = 10
    )
    if total_num_trajectory < num_trajectory
        error("total_num_trajectory should be greater than num_trajectory preferably atleast 3-4 times higher")
    end
    if total_num_trajectory < 1
        throw(ArgumentError("reducing over an empty collection is not allowed; consider supplying `init` to the reducer"))
    end
    grids = [
        range(p_range[i][1], stop = p_range[i][2], length = p_steps[i])
            for i in 1:length(p_range)
    ]
    indices = Vector{Int}(undef, length(p_steps))
    all_idxs = Matrix{Int}(undef, length(p_range), len_design_mat)
    squared_steps = Vector{Float64}(undef, length(p_range))
    matrix_array = Vector{MatSpread{Matrix{Float64}, Float64}}(undef, total_num_trajectory)
    for i in 1:total_num_trajectory
        mat = Matrix{Float64}(undef, size(all_idxs))
        generate_design_matrix!(mat, grids, p_steps, rng, indices, all_idxs)
        if len_design_mat == 0
            throw(ArgumentError("reducing over an empty collection is not allowed; consider supplying `init` to the reducer"))
        end
        matrix_array[i] = MatSpread(mat, calculate_spread(mat, squared_steps))
    end
    sort!(matrix_array, by = x -> x.spread, rev = true)
    matrices = [matrix_array[i].mat for i in 1:num_trajectory]
    isempty(matrices) && throw(ArgumentError("reducing over an empty collection is not allowed; consider supplying `init` to the reducer"))
    return reduce(hcat, matrices)
end

function gsa(
        f, method::Morris, p_range::AbstractVector; batch = false,
        rng::AbstractRNG = Random.default_rng(), kwargs...
    )
    (;
        p_steps, relative_scale, num_trajectory, total_num_trajectory,
        len_design_mat,
    ) = method
    if !(length(p_steps) == length(p_range))
        for i in 1:(length(p_range) - length(p_steps))
            push!(p_steps, 100)
        end
    end

    design_matrices = sample_matrices(
        p_range, p_steps, rng;
        num_trajectory = num_trajectory,
        total_num_trajectory = total_num_trajectory,
        len_design_mat = len_design_mat
    )

    multioutput = false
    desol = false
    local y_size
    if batch
        all_y = f(design_matrices)
        multioutput = all_y isa AbstractMatrix
    else
        _y = [f(design_matrices[:, i]) for i in 1:size(design_matrices, 2)]
        multioutput = !(eltype(_y) <: Number)
        if eltype(_y) <: RecursiveArrayTools.AbstractVectorOfArray
            y_size = size(_y[1])
            _y = vec.(_y)
            desol = true
        end
        all_y = multioutput ? reduce(hcat, _y) : _y
    end

    effects = []
    for i in 1:num_trajectory
        y1 = multioutput ? all_y[:, (i - 1) * len_design_mat + 1] :
            all_y[(i - 1) * len_design_mat + 1]
        for j in ((i - 1) * len_design_mat + 1):((i * len_design_mat) - 1)
            y2 = y1
            del = design_matrices[:, j + 1] - design_matrices[:, j]
            change_index = 0
            for k in 1:length(del)
                if abs(del[k]) > 0
                    change_index = k
                    break
                end
            end
            del = sum(del)
            y1 = multioutput ? all_y[:, j + 1] : all_y[j + 1]
            if relative_scale == false
                effect = @. (y1 - y2) / (del)
                elem_effect = y1 isa Number ? effect : mean(effect, dims = 2)
            else
                if del > 0
                    effect = @. (y1 - y2) / (y2 * del)
                    elem_effect = y1 isa Number ? effect : mean(effect, dims = 2)
                else
                    effect = @. (y1 - y2) / (y1 * del)
                    elem_effect = y1 isa Number ? effect : mean(effect, dims = 2)
                end
            end
            if change_index > 0
                if isempty(effects)
                    effects = [typeof(elem_effect)[] for _ in eachindex(p_range)]
                end
                push!(effects[change_index], elem_effect)
            end
        end
    end
    effect_prototype = first(Iterators.flatten(effects))
    means = eltype(effects[1])[]
    means_star = eltype(effects[1])[]
    variances = eltype(effects[1])[]
    for k in effects
        if !isempty(k)
            push!(means, mean(k))
            push!(means_star, mean(x -> abs.(x), k))
            push!(variances, var(k))
        else
            push!(means, zero(effect_prototype))
            push!(means_star, zero(effect_prototype))
            push!(variances, zero(effect_prototype))
        end
    end
    if desol
        f_shape = x -> [reshape(x[:, i], y_size) for i in 1:size(x, 2)]
        means = map(f_shape, means)
        means_star = map(f_shape, means_star)
        variances = map(f_shape, variances)
    end
    return MorrisResult(
        reduce(hcat, means), reduce(hcat, means_star), reduce(hcat, variances),
        effects
    )
end
