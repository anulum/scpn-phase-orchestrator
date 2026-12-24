# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Combinatorial Hodge decomposition (Julia port)

"""
hodge.jl — combinatorial (Helmholtz–Hodge) decomposition of the
Kuramoto coupling current into gradient, curl, and harmonic edge
flows.

``hodge_decomposition(knm_flat, phases, n, edges_flat, n_edges,
tris_flat, n_tris)`` returns three flattened row-major ``N×N``
antisymmetric flow matrices ``(grad, curl, harmonic)``.

The alternating edge flow is ``f_ij = ½(K_ij + K_ji)·sin(θ_j − θ_i)``.
With node–edge incidence ``B1`` and edge–triangle incidence ``B2``,
``f_grad = B1ᵀ L0⁺ (B1 f)``, ``f_curl = B2 L2⁺ (B2ᵀ f)``, and
``f_harm = f − f_grad − f_curl``. With more triangles than edges the same
curl projection is solved in the space of the edges,
``f_curl = (B2 B2ᵀ)⁺ (B2 B2ᵀ f)``. The pseudoinverse uses a relative
cutoff ``rtol = 1e-9`` shared with the Python reference. Node indices
in ``edges_flat`` / ``tris_flat`` are 0-based.
"""

module HodgeJL

using LinearAlgebra

export hodge_decomposition

const PINV_RTOL = 1e-9
const TriangleEdges = NTuple{3,Tuple{Int,Float64}}

"""Return ``B2 * values``, the edge flow of the given triangle circulations."""
function triangle_boundary(
    tri_edges::Vector{TriangleEdges}, values::Vector{Float64}, ne::Int
)
    flow = zeros(Float64, ne)
    for (triangle, value) in zip(tri_edges, values), (edge, sign) in triangle
        flow[edge] += sign * value
    end
    return flow
end

"""
Project an edge flow onto the image of ``B2``.

``B2 (B2ᵀ B2)⁺ B2ᵀ`` and ``(B2 B2ᵀ)⁺ B2 B2ᵀ`` are the same projection; the
smaller of the two matrices is solved.
"""
function curl_projection(tri_edges::Vector{TriangleEdges}, flow::Vector{Float64})
    ne = length(flow)
    nt = length(tri_edges)
    circulation = zeros(Float64, nt)
    for t in 1:nt, (edge, sign) in tri_edges[t]
        circulation[t] += sign * flow[edge]
    end
    nt == 0 && return zeros(Float64, ne)
    if nt <= ne
        l2 = zeros(Float64, nt, nt)
        for t in 1:nt, u in 1:nt
            for (et, st) in tri_edges[t], (eu, su) in tri_edges[u]
                if et == eu
                    l2[t, u] += st * su
                end
            end
        end
        return triangle_boundary(tri_edges, pinv(l2; rtol = PINV_RTOL) * circulation, ne)
    end
    edge_laplacian = zeros(Float64, ne, ne)
    for triangle in tri_edges, (et, st) in triangle, (eu, su) in triangle
        edge_laplacian[et, eu] += st * su
    end
    source = triangle_boundary(tri_edges, circulation, ne)
    return pinv(edge_laplacian; rtol = PINV_RTOL) * source
end

function hodge_decomposition(
    knm_flat::AbstractVector{Float64},
    phases::AbstractVector{Float64},
    n::Integer,
    edges_flat::AbstractVector{<:Integer},
    n_edges::Integer,
    tris_flat::AbstractVector{<:Integer},
    n_tris::Integer,
)
    big_n = Int(n)
    ne = Int(n_edges)
    nt = Int(n_tris)
    length(knm_flat) == big_n * big_n || error("knm shape mismatch")
    length(phases) == big_n || error("phases shape mismatch")

    edge_i = Vector{Int}(undef, ne)
    edge_j = Vector{Int}(undef, ne)
    flow = zeros(Float64, ne)
    @inbounds for e in 1:ne
        i = Int(edges_flat[2 * (e - 1) + 1])
        j = Int(edges_flat[2 * (e - 1) + 2])
        edge_i[e] = i
        edge_j[e] = j
        kij = knm_flat[i * big_n + j + 1]
        kji = knm_flat[j * big_n + i + 1]
        ksym = 0.5 * (kij + kji)
        flow[e] = ksym * sin(phases[j + 1] - phases[i + 1])
    end

    # L0 = B1 B1ᵀ and div = B1 f.
    l0 = zeros(Float64, big_n, big_n)
    divf = zeros(Float64, big_n)
    @inbounds for e in 1:ne
        i = edge_i[e] + 1
        j = edge_j[e] + 1
        l0[i, i] += 1.0
        l0[j, j] += 1.0
        l0[i, j] -= 1.0
        l0[j, i] -= 1.0
        divf[i] -= flow[e]
        divf[j] += flow[e]
    end
    potential = ne == 0 ? zeros(Float64, big_n) : pinv(l0; rtol = PINV_RTOL) * divf
    f_grad = zeros(Float64, ne)
    @inbounds for e in 1:ne
        f_grad[e] = potential[edge_j[e] + 1] - potential[edge_i[e] + 1]
    end

    emap = Dict{Tuple{Int,Int},Int}()
    @inbounds for e in 1:ne
        emap[(edge_i[e], edge_j[e])] = e
    end
    tri_edges = Vector{TriangleEdges}(undef, nt)
    @inbounds for t in 1:nt
        i = Int(tris_flat[3 * (t - 1) + 1])
        j = Int(tris_flat[3 * (t - 1) + 2])
        k = Int(tris_flat[3 * (t - 1) + 3])
        tri_edges[t] = (
            (emap[(i, j)], 1.0),
            (emap[(j, k)], 1.0),
            (emap[(i, k)], -1.0),
        )
    end
    f_curl = curl_projection(tri_edges, flow)

    grad_m = zeros(Float64, big_n * big_n)
    curl_m = zeros(Float64, big_n * big_n)
    harm_m = zeros(Float64, big_n * big_n)
    @inbounds for e in 1:ne
        i = edge_i[e]
        j = edge_j[e]
        g = f_grad[e]
        c = f_curl[e]
        h = flow[e] - g - c
        grad_m[i * big_n + j + 1] = g
        grad_m[j * big_n + i + 1] = -g
        curl_m[i * big_n + j + 1] = c
        curl_m[j * big_n + i + 1] = -c
        harm_m[i * big_n + j + 1] = h
        harm_m[j * big_n + i + 1] = -h
    end
    return grad_m, curl_m, harm_m
end

end  # module
