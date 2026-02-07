"""
FRW 배경에서의 아인슈타인 텐서 — 2차 섭동까지
================================================

g_{μν} = ḡ_{μν} + ε δg^{(1)}_{μν} + ε² δg^{(2)}_{μν}

이 모듈은 Conformal Newtonian 게이지(B=E=0) 스칼라 섭동 위주로
크리스토펠 기호, 리만/리치 텐서, 아인슈타인 텐서를 ε²까지 전개한다.

시그니처: (-,+,+,+), conformal time η, 평탄 FRW (K=0).

참고: Malik & Wands, Phys.Rept.475:1-51 (2009), arXiv:0307055
      Nakamura (2007), arXiv:0602577
      Bruni, Matarrese, Mollerach, Sonego (1997)
"""

import sympy as sp
from sympy import (
    symbols, Function, Matrix, Rational,
    diff, simplify, Array, MutableDenseNDimArray,
    pprint,
)

# ──────────────────────────────────────────────
# 좌표 및 기본 기호
# ──────────────────────────────────────────────
eta = symbols("eta")
x, y, z = symbols("x y z")
coords = [eta, x, y, z]
n_dim = 4

# 스케일 팩터
a = Function("a")(eta)
a_dot = diff(a, eta)                     # a' = da/dη
H = a_dot / a                            # conformal Hubble: H = a'/a

# 섭동 전개 파라미터
eps = symbols("epsilon")

# ──────────────────────────────────────────────
# 1차 스칼라 퍼터베이션 (Conformal Newtonian 게이지: B=E=0)
# ──────────────────────────────────────────────
Phi = Function("Phi")(eta, x, y, z)      # Bardeen potential (lapse)
Psi = Function("Psi")(eta, x, y, z)      # Bardeen potential (curvature)

# 2차 스칼라 퍼터베이션
Phi2 = Function("Phi2")(eta, x, y, z)    # 2차 lapse
Psi2 = Function("Psi2")(eta, x, y, z)    # 2차 curvature

# 2차 벡터: 시프트 벡터 ω_i  (divergence-free)
omega = [Function(f"omega_{i}")(eta, x, y, z) for i in range(1, 4)]

# 2차 텐서: chi_{ij} (TT)
chi_sym = {}
for i in range(3):
    for j in range(i, 3):
        chi_sym[(i, j)] = Function(f"chi_{i+1}{j+1}")(eta, x, y, z)
        if i != j:
            chi_sym[(j, i)] = chi_sym[(i, j)]


# ==============================================================
#  메트릭 구성  g_{μν} = ḡ + ε δg^(1) + ε² δg^(2)
# ==============================================================
def build_metric():
    """
    전체 메트릭을 ε² 까지 구성.

    Conformal Newtonian 게이지 (1차):
        g_{00} = -a²(1 + 2εΦ + ε²Φ₂)
        g_{0i} = ε² a² ω_i
        g_{ij} = a²[(1 - 2εΨ - ε²Ψ₂)δ_{ij} + ε² χ_{ij}]
    """
    g = MutableDenseNDimArray.zeros(4, 4)

    # (0,0)
    g[0, 0] = -a**2 * (1 + 2*eps*Phi + eps**2 * Phi2)

    # (0,i): 2차 벡터
    for i in range(3):
        g[0, i+1] = eps**2 * a**2 * omega[i]
        g[i+1, 0] = g[0, i+1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0
            g[i+1, j+1] = a**2 * (
                (1 - 2*eps*Psi - eps**2 * Psi2) * kron
                + eps**2 * chi_sym.get((i, j), 0)
            )

    return g


def build_inverse_metric():
    """
    역 메트릭 g^{μν}를 ε²까지.

    g^{00} = -a^{-2}(1 - 2εΦ + ε²(4Φ² - Φ₂))
    g^{0i} = -ε² a^{-2} ω^i
    g^{ij} =  a^{-2}[(1 + 2εΨ + ε²(4Ψ² + Ψ₂))δ^{ij} - ε² χ^{ij}]
    """
    g_inv = MutableDenseNDimArray.zeros(4, 4)

    # (0,0)
    g_inv[0, 0] = -(1 - 2*eps*Phi + eps**2*(4*Phi**2 - Phi2)) / a**2

    # (0,i)
    for i in range(3):
        g_inv[0, i+1] = -eps**2 * omega[i] / a**2
        g_inv[i+1, 0] = g_inv[0, i+1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0
            g_inv[i+1, j+1] = (
                (1 + 2*eps*Psi + eps**2*(4*Psi**2 + Psi2)) * kron
                - eps**2 * chi_sym.get((i, j), 0)
            ) / a**2

    return g_inv


# ==============================================================
#  크리스토펠 기호  Γ^λ_{μν}
# ==============================================================
def christoffel_symbols(g, g_inv):
    """
    Γ^λ_{μν} = ½ g^{λρ} (∂_μ g_{νρ} + ∂_ν g_{μρ} - ∂_ρ g_{μν})
    """
    Gamma = MutableDenseNDimArray.zeros(4, 4, 4)

    for lam in range(4):
        for mu in range(4):
            for nu in range(mu, 4):  # 대칭성 이용
                val = sp.Integer(0)
                for rho in range(4):
                    val += Rational(1, 2) * g_inv[lam, rho] * (
                        diff(g[nu, rho], coords[mu])
                        + diff(g[mu, rho], coords[nu])
                        - diff(g[mu, nu], coords[rho])
                    )
                Gamma[lam, mu, nu] = val
                Gamma[lam, nu, mu] = val  # 하부 인덱스 대칭

    return Gamma


# ==============================================================
#  리만 텐서  R^ρ_{σμν}
# ==============================================================
def riemann_tensor(Gamma):
    """
    R^ρ_{σμν} = ∂_μ Γ^ρ_{νσ} - ∂_ν Γ^ρ_{μσ}
                + Γ^ρ_{μλ} Γ^λ_{νσ} - Γ^ρ_{νλ} Γ^λ_{μσ}
    """
    R = MutableDenseNDimArray.zeros(4, 4, 4, 4)

    for rho in range(4):
        for sig in range(4):
            for mu in range(4):
                for nu in range(mu+1, 4):  # 반대칭 R^ρ_{σμν} = -R^ρ_{σνμ}
                    val = (
                        diff(Gamma[rho, nu, sig], coords[mu])
                        - diff(Gamma[rho, mu, sig], coords[nu])
                    )
                    for lam in range(4):
                        val += (
                            Gamma[rho, mu, lam] * Gamma[lam, nu, sig]
                            - Gamma[rho, nu, lam] * Gamma[lam, mu, sig]
                        )
                    R[rho, sig, mu, nu] = val
                    R[rho, sig, nu, mu] = -val

    return R


# ==============================================================
#  리치 텐서  R_{μν} = R^λ_{μλν}
# ==============================================================
def ricci_tensor(R):
    """R_{μν} = R^λ_{μλν}"""
    Ric = MutableDenseNDimArray.zeros(4, 4)

    for mu in range(4):
        for nu in range(mu, 4):
            val = sp.Integer(0)
            for lam in range(4):
                val += R[lam, mu, lam, nu]
            Ric[mu, nu] = val
            Ric[nu, mu] = val  # 대칭

    return Ric


# ==============================================================
#  리치 스칼라  R = g^{μν} R_{μν}
# ==============================================================
def ricci_scalar(g_inv, Ric):
    """R = g^{μν} R_{μν}"""
    R_scalar = sp.Integer(0)
    for mu in range(4):
        for nu in range(4):
            R_scalar += g_inv[mu, nu] * Ric[mu, nu]
    return R_scalar


# ==============================================================
#  아인슈타인 텐서  G_{μν} = R_{μν} - ½ g_{μν} R
# ==============================================================
def einstein_tensor(g, g_inv, Ric, R_scalar):
    """G_{μν} = R_{μν} - ½ g_{μν} R"""
    G = MutableDenseNDimArray.zeros(4, 4)
    for mu in range(4):
        for nu in range(mu, 4):
            G[mu, nu] = Ric[mu, nu] - Rational(1, 2) * g[mu, nu] * R_scalar
            G[nu, mu] = G[mu, nu]
    return G


# ==============================================================
#  ε 차수별 전개  (0차, 1차, 2차)
# ==============================================================
def expand_in_epsilon(expr, order=2):
    """
    expr을 ε에 대해 Taylor 전개하여 지정 차수의 계수를 반환.

    Returns
    -------
    dict : {0: expr_0th, 1: expr_1st, 2: expr_2nd}
    """
    result = {}
    series = sp.series(expr, eps, 0, order + 1)
    for n in range(order + 1):
        coeff = series.coeff(eps, n)
        result[n] = simplify(coeff)
    return result


# ==============================================================
#  0차 아인슈타인 텐서 (FRW 배경) — 해석적 결과
# ==============================================================
def einstein_background_analytic():
    """
    평탄 FRW 배경의 아인슈타인 텐서 (conformal time).

    ḡ_{μν} = a²(η) diag(-1,1,1,1)

    G̅_{00} = 3H²
    G̅_{0i} = 0
    G̅_{ij} = -(2H' + H²) δ_{ij}

    여기서 H = a'/a (conformal Hubble).
    """
    H_conf = a_dot / a
    H_prime = diff(H_conf, eta)

    G_bar = MutableDenseNDimArray.zeros(4, 4)
    G_bar[0, 0] = 3 * H_conf**2
    for i in range(3):
        G_bar[i+1, i+1] = -(2 * H_prime + H_conf**2)

    return G_bar


# ==============================================================
#  1차 스칼라 아인슈타인 텐서 — 해석적 결과
#  (Conformal Newtonian 게이지, B=E=0)
# ==============================================================
def einstein_1st_scalar_analytic():
    """
    1차 스칼라 아인슈타인 텐서 δG^{(1)}_{μν}.

    Conformal Newtonian 게이지(B=E=0):

    δG^{(1)}_{00} = 2[ 3H(HΦ + Ψ') - ∇²Ψ ]

    δG^{(1)}_{0i} = 2[ Ψ' + HΦ ]_{,i}

    δG^{(1)}_{ij} = [ 2Ψ'' + (2H' + H²)(2Φ) + H(2Ψ' + 2Φ')
                       + ∇²(Φ - Ψ) ] δ_{ij}
                     - (Φ - Ψ)_{,ij}

    (flat-space Laplacian: ∇² = ∂²_x + ∂²_y + ∂²_z)
    """
    spatial = [x, y, z]
    H_conf = a_dot / a
    H_prime = diff(H_conf, eta)

    # conformal time derivatives
    Phi_dot = diff(Phi, eta)
    Psi_dot = diff(Psi, eta)
    Psi_ddot = diff(Psi, eta, 2)

    # flat Laplacian
    lap_Psi = sum(diff(Psi, xi, 2) for xi in spatial)
    lap_diff = sum(diff(Phi - Psi, xi, 2) for xi in spatial)

    dG1 = MutableDenseNDimArray.zeros(4, 4)

    # (0,0)
    dG1[0, 0] = 2 * (3*H_conf*(H_conf*Phi + Psi_dot) - lap_Psi)

    # (0,i)
    for i in range(3):
        dG1[0, i+1] = 2 * diff(Psi_dot + H_conf * Phi, spatial[i])
        dG1[i+1, 0] = dG1[0, i+1]

    # (i,j)
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0
            dG1[i+1, j+1] = (
                (2*Psi_ddot
                 + 2*(2*H_prime + H_conf**2)*Phi
                 + H_conf*(2*Psi_dot + 2*Phi_dot)
                 + lap_diff
                ) * kron
                - diff(Phi - Psi, spatial[i], spatial[j])
            )

    return dG1


# ==============================================================
#  2차 스칼라 아인슈타인 텐서 — 해석적 결과
#  (Conformal Newtonian 게이지, 스칼라 only, 순수 2차항)
# ==============================================================
def einstein_2nd_scalar_analytic():
    """
    2차 스칼라 아인슈타인 텐서 δG^{(2)}_{μν}.

    2차 소스항은 1차 퍼터베이션의 이차 곱으로 구성.
    아래는 주요 성분 (Conformal Newtonian 게이지):

    ── (0,0) 성분 ──
    δG^{(2)}_{00} = 2[3H(HΦ₂ + Ψ₂') - ∇²Ψ₂]     ← 선형부 (Φ₂,Ψ₂)
                  + S^{(2)}_{00}                      ← 2차 소스

    S^{(2)}_{00} = -12H² Φ² - 12H Φ Ψ'
                   + 2(∇Ψ)² + 4Φ ∇²Ψ
                   - 2(Ψ')²

    ── (0,i) 성분 ──
    δG^{(2)}_{0i} = 2(Ψ₂' + HΦ₂)_{,i} + S^{(2)}_{0i}

    S^{(2)}_{0i} = 4(Ψ' Φ_{,i} + Φ Ψ'_{,i})
                  - 4Ψ' Ψ_{,i}

    ── (i,j) 성분 (대각, i=j) ──
    δG^{(2)}_{ii} = [선형부(Φ₂,Ψ₂)] + S^{(2)}_{ij} δ_{ij} + ...

    S^{(2)} 대각 기여:
      = 2(Ψ')² + 4Φ Ψ'' + 4HΦ(2Φ' + 2Ψ')
        + 4(2H' + H²)Φ²
        + (∂_k Φ)(∂_k Φ) - (∂_k Ψ)(∂_k Ψ)  [summed]
        - 2Φ ∇²(Φ-Ψ)

    Returns
    -------
    dG2 : MutableDenseNDimArray(4,4)
        전체 2차 (선형 + 소스) 아인슈타인 텐서
    """
    spatial = [x, y, z]
    H_conf = a_dot / a
    H_prime = diff(H_conf, eta)

    Phi_dot = diff(Phi, eta)
    Psi_dot = diff(Psi, eta)
    Psi_ddot = diff(Psi, eta, 2)
    Phi2_dot = diff(Phi2, eta)
    Psi2_dot = diff(Psi2, eta)
    Psi2_ddot = diff(Psi2, eta, 2)

    lap_Psi2 = sum(diff(Psi2, xi, 2) for xi in spatial)
    lap_diff2 = sum(diff(Phi2 - Psi2, xi, 2) for xi in spatial)

    # ∇Ψ · ∇Ψ,  ∇Φ · ∇Φ
    grad_Psi_sq = sum(diff(Psi, xi)**2 for xi in spatial)
    grad_Phi_sq = sum(diff(Phi, xi)**2 for xi in spatial)
    lap_Psi = sum(diff(Psi, xi, 2) for xi in spatial)
    lap_PhimPsi = sum(diff(Phi - Psi, xi, 2) for xi in spatial)

    dG2 = MutableDenseNDimArray.zeros(4, 4)

    # ── (0,0) ──
    # 선형부 (Φ₂, Ψ₂ 의 1차 구조)
    linear_00 = 2 * (3*H_conf*(H_conf*Phi2 + Psi2_dot) - lap_Psi2)

    # 2차 소스
    S00 = (
        -12 * H_conf**2 * Phi**2
        - 12 * H_conf * Phi * Psi_dot
        + 2 * grad_Psi_sq
        + 4 * Phi * lap_Psi
        - 2 * Psi_dot**2
    )

    dG2[0, 0] = linear_00 + S00

    # ── (0,i) ──
    for i in range(3):
        linear_0i = 2 * diff(Psi2_dot + H_conf * Phi2, spatial[i])

        S0i = (
            4 * (Psi_dot * diff(Phi, spatial[i])
                 + Phi * diff(Psi_dot, spatial[i]))
            - 4 * Psi_dot * diff(Psi, spatial[i])
        )

        dG2[0, i+1] = linear_0i + S0i
        dG2[i+1, 0] = dG2[0, i+1]

    # ── (i,j) ──
    for i in range(3):
        for j in range(3):
            kron = 1 if i == j else 0

            # 선형부 (Φ₂, Ψ₂)
            linear_ij = (
                (2*Psi2_ddot
                 + 2*(2*H_prime + H_conf**2)*Phi2
                 + H_conf*(2*Psi2_dot + 2*Phi2_dot)
                 + lap_diff2
                ) * kron
                - diff(Phi2 - Psi2, spatial[i], spatial[j])
            )

            # 2차 소스 (대각 기여)
            S_diag = (
                2 * Psi_dot**2
                + 4 * Phi * Psi_ddot
                + 4 * H_conf * Phi * (2*Phi_dot + 2*Psi_dot)
                + 4 * (2*H_prime + H_conf**2) * Phi**2
                + grad_Phi_sq - grad_Psi_sq
                - 2 * Phi * lap_PhimPsi
            )

            # 2차 소스 (비대각 기여)
            S_offdiag = (
                - 2 * diff(Phi, spatial[i]) * diff(Phi, spatial[j])
                + 2 * diff(Psi, spatial[i]) * diff(Psi, spatial[j])
                + 4 * Phi * diff(Phi - Psi, spatial[i], spatial[j])
                - 4 * diff(Psi, spatial[i]) * diff(Phi, spatial[j])
            )

            # 대각은 kron으로 곱하고, 비대각은 항상 더함
            dG2[i+1, j+1] = linear_ij + S_diag * kron + S_offdiag

    return dG2


# ==============================================================
#  수치적(symbolic) 검증: 전체 파이프라인
# ==============================================================
def compute_full_einstein(verbose=True):
    """
    메트릭 → 크리스토펠 → 리만 → 리치 → 아인슈타인 텐서 전체 계산.

    주의: 이 함수는 심볼릭 계산이므로 매우 느릴 수 있습니다.
    간단한 검증용으로만 사용하세요.
    """
    if verbose:
        print("메트릭 구성 중...")
    g = build_metric()
    g_inv = build_inverse_metric()

    if verbose:
        print("크리스토펠 기호 계산 중...")
    Gamma = christoffel_symbols(g, g_inv)

    if verbose:
        print("리치 텐서 계산 중 (리만 건너뛰고 직접)...")
    # 리치 텐서 직접 계산 (리만 전체는 너무 큼)
    Ric = ricci_from_christoffel(Gamma)

    if verbose:
        print("리치 스칼라 계산 중...")
    R_sc = ricci_scalar(g_inv, Ric)

    if verbose:
        print("아인슈타인 텐서 계산 중...")
    G = einstein_tensor(g, g_inv, Ric, R_sc)

    return G


def ricci_from_christoffel(Gamma):
    """
    리치 텐서를 크리스토펠로부터 직접 계산 (리만 텐서를 거치지 않음).

    R_{μν} = ∂_λ Γ^λ_{μν} - ∂_ν Γ^λ_{μλ}
             + Γ^λ_{λσ} Γ^σ_{μν} - Γ^λ_{νσ} Γ^σ_{μλ}
    """
    Ric = MutableDenseNDimArray.zeros(4, 4)

    for mu in range(4):
        for nu in range(mu, 4):
            val = sp.Integer(0)
            for lam in range(4):
                # ∂_λ Γ^λ_{μν}
                val += diff(Gamma[lam, mu, nu], coords[lam])
                # - ∂_ν Γ^λ_{μλ}
                val -= diff(Gamma[lam, mu, lam], coords[nu])

                for sig in range(4):
                    # + Γ^λ_{λσ} Γ^σ_{μν}
                    val += Gamma[lam, lam, sig] * Gamma[sig, mu, nu]
                    # - Γ^λ_{νσ} Γ^σ_{μλ}
                    val -= Gamma[lam, nu, sig] * Gamma[sig, mu, lam]

            Ric[mu, nu] = val
            Ric[nu, mu] = val

    return Ric


# ==============================================================
#  MAIN: 해석적 결과 출력
# ==============================================================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("  FRW 배경에서의 아인슈타인 텐서 — 2차 섭동까지")
    print("  Conformal Newtonian 게이지 (B=E=0)")
    print("=" * 70)

    # ── 0차: 배경 ──
    print("\n" + "-" * 70)
    print("  [0차] 배경 아인슈타인 텐서  G̅_{μν}")
    print("  H = a'/a (conformal Hubble)")
    print("-" * 70)
    G0 = einstein_background_analytic()
    labels = ["η", "x", "y", "z"]
    for mu in range(4):
        for nu in range(mu, 4):
            val = G0[mu, nu]
            if val != 0:
                print(f"\n  G̅_{{{labels[mu]}{labels[nu]}}} =")
                pprint(simplify(val), use_unicode=True, num_columns=120)

    # ── 1차: 스칼라 ──
    print("\n" + "-" * 70)
    print("  [1차] 스칼라 아인슈타인 텐서  δG^{(1)}_{μν}")
    print("-" * 70)
    G1 = einstein_1st_scalar_analytic()
    for mu in range(4):
        for nu in range(mu, 4):
            val = G1[mu, nu]
            if val != 0:
                print(f"\n  δG^(1)_{{{labels[mu]}{labels[nu]}}} =")
                pprint(val, use_unicode=True, num_columns=120)

    # ── 2차: 스칼라 소스 ──
    print("\n" + "-" * 70)
    print("  [2차] 스칼라 아인슈타인 텐서  δG^{(2)}_{μν}")
    print("  (선형부 in Φ₂,Ψ₂ + 2차 소스 in Φ²,ΨΦ,...)")
    print("-" * 70)
    G2 = einstein_2nd_scalar_analytic()
    for mu in range(4):
        for nu in range(mu, 4):
            val = G2[mu, nu]
            if val != 0:
                print(f"\n  δG^(2)_{{{labels[mu]}{labels[nu]}}} =")
                pprint(val, use_unicode=True, num_columns=120)

    # ── 프리드만 방정식 (0차 아인슈타인 = 8πG T̄) ──
    print("\n" + "-" * 70)
    print("  [참고] 프리드만 방정식 (배경 아인슈타인 방정식)")
    print("-" * 70)

    rho_bar = Function("rho_bar")(eta)
    p_bar = Function("p_bar")(eta)
    G_N = symbols("G_N")   # 뉴턴 상수

    print("\n  G̅_{00} = 8πG T̅_{00}")
    print(f"    ⟹  3H² = 8πG a² ρ̄    (프리드만 제1방정식)")

    print("\n  G̅_{ij} = 8πG T̅_{ij}")
    print(f"    ⟹  2H' + H² = -8πG a² p̄  (프리드만 제2방정식)")

    print("\n" + "=" * 70)
    print("  완료")
    print("=" * 70)
