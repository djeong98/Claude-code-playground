"""
FRW 배경에서의 메트릭 텐서 퍼터베이션
======================================

SVT (Scalar-Vector-Tensor) 분해:
  - 1차(first-order): 스칼라 퍼터베이션 (Φ, Ψ, B, E)
  - 2차(second-order): 벡터 퍼터베이션 (S_i, F_i) + 텐서 퍼터베이션 (h_ij)

Conformal time(η) 사용, 시그니처 (-,+,+,+), 평탄 FRW (K=0).

참고:
  Bardeen (1980), Kodama & Sasaki (1984), Malik & Wands (2009)
"""

import sympy as sp
from sympy import symbols, Function, Matrix, diag, sqrt, Rational, pprint, latex

# ──────────────────────────────────────────────
# 0. 좌표 및 기본 기호 정의
# ──────────────────────────────────────────────
eta = symbols("eta")               # conformal time
x, y, z = symbols("x y z")        # 공간 좌표
coords = [eta, x, y, z]           # x^μ = (η, x^i)

# 스케일 팩터
a = Function("a")(eta)            # a(η)

# 작은 파라미터 (섭동 전개 추적용)
eps = symbols("epsilon")


# ==============================================================
#  I. FRW 배경 메트릭  ḡ_{μν}
# ==============================================================
def frw_background():
    """
    평탄(K=0) FRW 배경 메트릭 (conformal time).

        ds² = a²(η) [ -dη² + δ_{ij} dx^i dx^j ]

    Returns
    -------
    g_bar : 4×4 Matrix
        ḡ_{μν}
    """
    g_bar = a**2 * diag(-1, 1, 1, 1)
    return g_bar


# ==============================================================
#  II. 1차 스칼라 퍼터베이션  δg^{(1,S)}_{μν}
# ==============================================================

# 스칼라 포텐셜 4개
Phi = Function("Phi")(eta, x, y, z)    # Newtonian potential  (g_{00} 쪽)
Psi = Function("Psi")(eta, x, y, z)    # curvature perturbation (g_{ij} 쪽)
B   = Function("B")(eta, x, y, z)      # shift scalar
E   = Function("E")(eta, x, y, z)      # anisotropic stress scalar


def scalar_perturbation_1st():
    """
    1차 스칼라 메트릭 퍼터베이션.

    Conformal Newtonian (종방향) 게이지를 포함한 일반형:

        δg^{(1,S)}_{00} = -2 a² Φ
        δg^{(1,S)}_{0i} =  a² B_{,i}
        δg^{(1,S)}_{ij} =  a² [ -2Ψ δ_{ij} + 2 E_{,ij} ]

    Returns
    -------
    dg1 : 4×4 Matrix
        ε · δg^{(1,S)}_{μν}   (ε 포함)
    """
    dg1 = sp.zeros(4)

    # (0,0)
    dg1[0, 0] = -2 * a**2 * Phi

    # (0,i) 및 (i,0): B 의 공간 미분
    spatial = [x, y, z]
    for i in range(3):
        dg1[0, i + 1] = a**2 * sp.diff(B, spatial[i])
        dg1[i + 1, 0] = dg1[0, i + 1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0
            dg1[i + 1, j + 1] = a**2 * (
                -2 * Psi * kron
                + 2 * sp.diff(E, spatial[i], spatial[j])
            )

    return eps * dg1


# ==============================================================
#  III. 2차 벡터 퍼터베이션  δg^{(2,V)}_{μν}
# ==============================================================

# 벡터 모드: divergence-free  ∂^i S_i = 0,  ∂^i F_i = 0
S1 = Function("S_1")(eta, x, y, z)
S2 = Function("S_2")(eta, x, y, z)
S3 = Function("S_3")(eta, x, y, z)

F1 = Function("F_1")(eta, x, y, z)
F2 = Function("F_2")(eta, x, y, z)
F3 = Function("F_3")(eta, x, y, z)

S_vec = [S1, S2, S3]    # shift 벡터 (solenoidal)
F_vec = [F1, F2, F3]    # 공간 벡터 (solenoidal)


def vector_perturbation_2nd():
    """
    2차 벡터 메트릭 퍼터베이션.

    조건: ∂^i S_i = 0,  ∂^i F_i = 0  (divergence-free)

        δg^{(2,V)}_{00} = 0
        δg^{(2,V)}_{0i} = -a² S_i
        δg^{(2,V)}_{ij} =  a² ( F_{i,j} + F_{j,i} )

    Returns
    -------
    dg2v : 4×4 Matrix
        ε² · δg^{(2,V)}_{μν}   (ε² 포함)
    """
    spatial = [x, y, z]
    dg2v = sp.zeros(4)

    # (0,i)
    for i in range(3):
        dg2v[0, i + 1] = -a**2 * S_vec[i]
        dg2v[i + 1, 0] = dg2v[0, i + 1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            dg2v[i + 1, j + 1] = a**2 * (
                sp.diff(F_vec[i], spatial[j])
                + sp.diff(F_vec[j], spatial[i])
            )

    return eps**2 * dg2v


# ==============================================================
#  IV. 2차 텐서 퍼터베이션  δg^{(2,T)}_{μν}
# ==============================================================

# 텐서 모드: transverse-traceless  h^i_i = 0,  ∂^j h_{ij} = 0
# 대칭 + traceless → 독립 성분 2개 (h_+, h_×)
# 일반 3×3 대칭 텐서로 표현 (조건은 별도 부과)
h11 = Function("h_11")(eta, x, y, z)
h12 = Function("h_12")(eta, x, y, z)
h13 = Function("h_13")(eta, x, y, z)
h22 = Function("h_22")(eta, x, y, z)
h23 = Function("h_23")(eta, x, y, z)
h33 = Function("h_33")(eta, x, y, z)

# h_ij 매트릭스 (대칭)
h_TT = Matrix([
    [h11, h12, h13],
    [h12, h22, h23],
    [h13, h23, h33],
])

# TT 조건
# trace-free:  h11 + h22 + h33 = 0
# transverse:  ∂_j h_{ij} = 0  (각 행에 대해)


def tensor_perturbation_2nd():
    """
    2차 텐서(중력파) 메트릭 퍼터베이션.

    조건: h^i_i = 0 (traceless),  ∂^j h_{ij} = 0 (transverse)

        δg^{(2,T)}_{00} = 0
        δg^{(2,T)}_{0i} = 0
        δg^{(2,T)}_{ij} = a² h_{ij}

    Returns
    -------
    dg2t : 4×4 Matrix
        ε² · δg^{(2,T)}_{μν}   (ε² 포함)
    """
    dg2t = sp.zeros(4)

    for i in range(3):
        for j in range(3):
            dg2t[i + 1, j + 1] = a**2 * h_TT[i, j]

    return eps**2 * dg2t


# ==============================================================
#  V. 전체 퍼터브드 메트릭
# ==============================================================
def full_perturbed_metric():
    """
    전체 메트릭:

        g_{μν} = ḡ_{μν}
                 + ε  · δg^{(1,S)}_{μν}          [1차 스칼라]
                 + ε² · δg^{(2,V)}_{μν}          [2차 벡터]
                 + ε² · δg^{(2,T)}_{μν}          [2차 텐서]

    Returns
    -------
    g_full : 4×4 Matrix
    """
    g_full = (
        frw_background()
        + scalar_perturbation_1st()
        + vector_perturbation_2nd()
        + tensor_perturbation_2nd()
    )
    return g_full


# ==============================================================
#  VI. 게이지 조건 / 제약 출력
# ==============================================================
def print_constraints():
    """SVT 분해에 필요한 조건들을 출력."""
    spatial = [x, y, z]

    print("=" * 60)
    print("  SVT 분해 제약 조건 (Constraints)")
    print("=" * 60)

    # 벡터 divergence-free
    div_S = sum(sp.diff(S_vec[i], spatial[i]) for i in range(3))
    div_F = sum(sp.diff(F_vec[i], spatial[i]) for i in range(3))
    print("\n[벡터] Divergence-free 조건:")
    print(f"  ∂^i S_i = {div_S} = 0")
    print(f"  ∂^i F_i = {div_F} = 0")

    # 텐서 traceless
    tr_h = h_TT.trace()
    print("\n[텐서] Trace-free 조건:")
    print(f"  h^i_i = {tr_h} = 0")

    # 텐서 transverse
    print("\n[텐서] Transverse 조건:")
    for i in range(3):
        div_row = sum(sp.diff(h_TT[i, j], spatial[j]) for j in range(3))
        print(f"  ∂^j h_{{{i+1}j}} = {div_row} = 0")


# ==============================================================
#  VII. Conformal Newtonian 게이지 (B=0, E=0)
# ==============================================================
def conformal_newtonian_gauge():
    """
    Conformal Newtonian (longitudinal) 게이지:
       B = 0,  E = 0

    이 게이지에서 1차 스칼라 퍼터베이션이 단순화됨:
        ds²_{scalar} = a²[-(1+2Φ)dη² + (1-2Ψ)δ_{ij}dx^i dx^j]
    """
    dg1_CN = sp.zeros(4)

    dg1_CN[0, 0] = -2 * a**2 * Phi

    for i in range(3):
        dg1_CN[i + 1, i + 1] = -2 * a**2 * Psi

    return eps * dg1_CN


# ==============================================================
#  VIII. 라인 엘리먼트 명시적 출력
# ==============================================================
def print_line_element():
    """전체 퍼터브드 라인 엘리먼트를 성분별로 출력."""
    g = full_perturbed_metric()
    coord_names = ["dη", "dx", "dy", "dz"]

    print("=" * 60)
    print("  전체 퍼터브드 메트릭  g_{μν}")
    print("  g = ḡ + ε·δg^(1,S) + ε²·δg^(2,V) + ε²·δg^(2,T)")
    print("=" * 60)

    for mu in range(4):
        for nu in range(mu, 4):
            comp = sp.simplify(g[mu, nu])
            if comp != 0:
                label = f"g_{{{coord_names[mu]},{coord_names[nu]}}}"
                print(f"\n{label} =")
                pprint(comp, use_unicode=True)


# ==============================================================
#  IX. 중력파 편극 (TT 게이지에서 + 와 × 모드)
# ==============================================================
h_plus  = Function("h_plus")(eta, x, y, z)
h_cross = Function("h_cross")(eta, x, y, z)


def gw_polarization_tensor():
    """
    z-방향 전파 중력파의 TT 게이지 편극 텐서:

        h_{ij} = h_+ e^+_{ij} + h_× e^×_{ij}

    여기서
        e^+ = diag(1, -1, 0)
        e^× = [[0,1,0],[1,0,0],[0,0,0]]
    """
    e_plus = Matrix([
        [1,  0, 0],
        [0, -1, 0],
        [0,  0, 0],
    ])
    e_cross = Matrix([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ])
    h_ij = h_plus * e_plus + h_cross * e_cross
    return h_ij


# ==============================================================
#  X. 역 메트릭 (배경 + 1차까지)
# ==============================================================
def inverse_metric_1st_order():
    """
    1차 스칼라까지의 역 메트릭 g^{μν}.

    Conformal Newtonian 게이지(B=E=0)에서:
        g^{00} = -a^{-2}(1 - 2Φ)
        g^{0i} = 0
        g^{ij} =  a^{-2}(1 + 2Ψ) δ^{ij}

    일반 게이지:
        g^{00} = -a^{-2}(1 - 2Φ)  + O(ε²)
        g^{0i} =  a^{-2} B^{,i}   + O(ε²)
        g^{ij} =  a^{-2}(δ^{ij}(1+2Ψ) - 2E^{,ij}) + O(ε²)
    """
    spatial = [x, y, z]
    g_inv = sp.zeros(4)

    # (0,0)
    g_inv[0, 0] = -(1 - 2 * eps * Phi) / a**2

    # (0,i)
    for i in range(3):
        g_inv[0, i + 1] = eps * sp.diff(B, spatial[i]) / a**2
        g_inv[i + 1, 0] = g_inv[0, i + 1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0
            g_inv[i + 1, j + 1] = (
                kron * (1 + 2 * eps * Psi)
                - 2 * eps * sp.diff(E, spatial[i], spatial[j])
            ) / a**2

    return g_inv


# ==============================================================
#  MAIN: 데모 실행
# ==============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  FRW 메트릭 텐서 퍼터베이션")
    print("  1차 스칼라 + 2차 벡터/텐서")
    print("=" * 60)

    # 배경
    print("\n\n[ 배경 메트릭 ḡ_{μν} = a²(η) · diag(-1,1,1,1) ]")
    pprint(frw_background(), use_unicode=True)

    # 1차 스칼라
    print("\n\n[ 1차 스칼라 퍼터베이션 δg^{(1,S)}_{μν} ]")
    dg1 = scalar_perturbation_1st()
    pprint(dg1.subs(eps, 1), use_unicode=True)

    # 2차 벡터
    print("\n\n[ 2차 벡터 퍼터베이션 δg^{(2,V)}_{μν} ]")
    dg2v = vector_perturbation_2nd()
    pprint(dg2v.subs(eps, 1), use_unicode=True)

    # 2차 텐서
    print("\n\n[ 2차 텐서 퍼터베이션 δg^{(2,T)}_{μν} ]")
    dg2t = tensor_perturbation_2nd()
    pprint(dg2t.subs(eps, 1), use_unicode=True)

    # 제약 조건
    print()
    print_constraints()

    # 중력파 편극
    print("\n\n[ z-방향 전파 중력파 편극 텐서 (TT 게이지) ]")
    pprint(gw_polarization_tensor(), use_unicode=True)

    # Conformal Newtonian 게이지
    print("\n\n[ Conformal Newtonian 게이지 (B=E=0) 1차 스칼라 ]")
    pprint(conformal_newtonian_gauge().subs(eps, 1), use_unicode=True)

    # 역 메트릭 (1차)
    print("\n\n[ 역 메트릭 g^{μν} (1차까지) ]")
    g_inv = inverse_metric_1st_order()
    pprint(g_inv, use_unicode=True)

    # 전체 라인 엘리먼트
    print()
    print_line_element()

    print("\n\n" + "=" * 60)
    print("  완료")
    print("=" * 60)
