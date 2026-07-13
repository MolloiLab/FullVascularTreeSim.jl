# Equation Index

This is a short lookup table for the main equations documented in this folder.

## Geometry

Tensor-product XCAT surface:

```math
\mathbf{S}(u,v)
=
\sum_{j=1}^{n_v}
\sum_{i=1}^{n_u}
B^v_{j,p_v}(v)
B^u_{i,p_u}(u)
\mathbf{P}_{j,i}
```

Area-equivalent XCAT ring radius:

```math
r_k = \sqrt{\frac{A_k}{\pi}}
```

XCAT centerline patch connection:

```math
(i^{*},j^{*}) =
\mathop{\mathrm{arg\,min}}\limits_{i,j}
\left\lVert
\mathbf{c}^{(p)}_i-\mathbf{c}^{(q)}_j
\right\rVert_2
```

Point-to-segment projection:

```math
t =
\mathrm{clamp}
\left(
\frac{(\mathbf{p}-\mathbf{a})\cdot(\mathbf{b}-\mathbf{a})}
{\left\lVert \mathbf{b}-\mathbf{a} \right\rVert_2^2},
0,1
\right)
```

```math
d =
\left\lVert \mathbf{p}-
\left(\mathbf{a}+t(\mathbf{b}-\mathbf{a})\right)
\right\rVert_2
```

Path length:

```math
L_{\mathrm{path}} =
\sum_i \left\lVert \mathbf{p}_i-\mathbf{p}_{i-1} \right\rVert_2
```

Connected arterial scaffold root:

```math
r = \mathop{\mathrm{arg\,max}}\limits_i d_i^{\mathrm{prox}}
```

Connected arterial scaffold attachment:

```math
(i^{*}, e^{*}, \mathbf{a}^{*})
=
\mathop{\mathrm{arg\,min}}\limits_{i\notin S,\ e\in\{1,n_i\},\ \mathbf{a}\in V_S}
\left\lVert \mathbf{x}_{i,e} - \mathbf{a} \right\rVert_2
```

Connector gap guard:

```math
\left\lVert \mathbf{x}_{i^{*},e^{*}} - \mathbf{a}^{*} \right\rVert_2
\le
\delta_{\max}
```

Tortuosity:

```math
\tau =
\frac{L_{\mathrm{path}}}
{\left\lVert \mathbf{p}_{\mathrm{end}}-\mathbf{p}_{\mathrm{start}}\right\rVert_2}
```

## Domain

Voxel volume:

```math
V =
N_{\mathrm{vox}}\Delta_x\Delta_y\Delta_z
```

Equivalent supply radius:

```math
r_{\mathrm{supply}}
=
\left(\frac{3V}{4\pi N}\right)^{1/3}
```

Final-subdivision terminal count:

```math
N_{\mathrm{final}}
=
N_{\mathrm{routed}}
f_{\mathrm{subdivision}}
```

Final exported-geometry coverage distance:

```math
d_{\min}(\mathbf{x})
=
\min_{s\in\mathcal{S}_{\mathrm{arterial}}}
\left\lVert
\mathbf{x}
-
\left(\mathbf{a}_s+t_s^*(\mathbf{b}_s-\mathbf{a}_s)\right)
\right\rVert_2
```

Shell balance cost:

```math
C_{\mathrm{shell}}
=
1+\lambda_{\mathrm{shell}}
\frac{|d_{\mathrm{outer}}-d_{\mathrm{cavity}}|}
{d_{\mathrm{outer}}+d_{\mathrm{cavity}}+10^{-9}}
```

Surface normal for signed distance:

```math
\mathbf{n}
=
\frac{\partial_u\mathbf{S}\times\partial_v\mathbf{S}}
{\left\lVert\partial_u\mathbf{S}\times\partial_v\mathbf{S}\right\rVert_2}
```

## Territory

Weighted effective distance:

```math
d_t^{\mathrm{eff}}(\mathbf{x})
=
\frac{d_t(\mathbf{x})}{w_t}
```

Owner:

```math
\mathrm{owner}(\mathbf{x})
=
\mathop{\mathrm{arg\,min}}\limits_t d_t^{\mathrm{eff}}(\mathbf{x})
```

Frontier condition:

```math
d_{\mathrm{eff}}w_t > r_{\mathrm{supply}}
```

Minimum frontier separation:

```math
\left\lVert \mathbf{x}-\mathbf{q} \right\rVert_2^2
\ge
r_{\mathrm{sep}}^2
```

Territory-floor move cost:

```math
\Delta c =
d_{\mathrm{new}}^{\mathrm{eff}}
-
d_{\mathrm{current}}^{\mathrm{eff}}
```

## Routing

Edge cost:

```math
c_{ij}
=
\left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

Implemented as multiplication:

```math
c_{ij}
=
\left\lVert \mathbf{x}_j-\mathbf{x}_i \right\rVert_2
\times C_{\mathrm{shell}}(\mathbf{m}_{ij})
```

Degenerate segment guard:

```math
\lVert \mathbf{b}-\mathbf{a}\rVert_2^2
\le
(10^{-6}\ \mathrm{cm})^2
```

Turn penalty:

```math
P_{\mathrm{turn}}
=
\lambda_{\mathrm{turn}}
\frac{1-\cos\alpha}{2}
\left\lVert \mathbf{d}_{\mathrm{out}} \right\rVert_2
```

A* priority:

```math
f(v)=D(v)+
\left\lVert \mathbf{x}_v-\mathbf{x}_{\mathrm{target}} \right\rVert_2
```

Laplacian path smoothing proposal:

```math
\mathbf{p}'_i =
0.25\mathbf{p}_{i-1}
+0.5\mathbf{p}_i
+0.25\mathbf{p}_{i+1}
```

Bounded route-mask projection:

```math
\Pi_R(\mathbf{p})
=
\mathop{\mathrm{arg\,min}}\limits_{\mathbf{x}\in\mathcal{C}_R(\mathbf{p})}
\lVert \mathbf{x}-\mathbf{p}\rVert_2
```

## Murray Diameter Law

Diameter from terminal count:

```math
d(N)=d_{\mathrm{term}}N^{1/\gamma}
```

Capacity:

```math
N(d)=\left(\frac{d}{d_{\mathrm{term}}}\right)^\gamma
```

Piecewise transition count:

```math
N_\tau =
\left(\frac{d_\tau}{d_{\mathrm{term}}}\right)^\gamma
```

Proximal diameter:

```math
d(N)=d_\tau\left(\frac{N}{N_\tau}\right)^{1/\gamma_p}
```

Symmetric branch half-angle:

```math
\theta =
\arccos\left(2^{2/\gamma-1}\right)
```

Binary subdivision levels:

```math
L =
\left\lceil
\gamma\log_2\left(\frac{d_p}{d_t}\right)
\right\rceil
```

Subdivision clip-orientation score:

```math
S_a =
\mathbf{1}_{\Omega}(\mathbf{x}_{p}+L\mathbf{e}_{1,a})
+
\mathbf{1}_{\Omega}(\mathbf{x}_{p}+L\mathbf{e}_{2,a})
```

## Hydraulics And Export

Poiseuille resistance:

```math
R =
\frac{8\mu L}{\pi(d/2)^4}
```

Hydraulic score:

```math
S_{\mathrm{hyd}}
=
\frac{G}{
1+\lambda_R\log(1+\widehat{R}_{\mathrm{cost}})
+\lambda_L L_{\mathrm{terminal}}/L_{\mathrm{ref}}
+\lambda_B B
}
```

Equivalent diameter for collapsed chain:

```math
d_{\mathrm{eq}}
=
2\left(
\frac{8\mu L}{\pi R}
\right)^{1/4}
```

Gravity head:

```math
H_{\mathrm{mmHg}}
=
\frac{\rho g \Delta z}{1333.22}
```
