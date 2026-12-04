# Formal Models

<!--Both puzzles are characterized by ***partially observable, deterministic finite labeled transition systems***. Learn more about their formal structures below.-->

### Puzzle A:

This puzzle is formalized as a ***partially observable, deterministic finite labeled transition system*** $\mathcal{M} = (S, A, δ, F, Obs, O)$, where: <br>

- **State space:** S := P × C × C, where a state is (pos, c, c_{-1})
- **Possible actions:** $A =$ {↑, ↓, ←, →}
- **Transition function:** δ((pos, c, c_{-1}), a) := (pos′, j, c) if pos′ is adjacent to a colored square where j is that square's color, and (pos′, c, c_{-1}) otherwise
- **Final states:** F := {(pos, c, c_{-1}) ∈ S | pos ∈ P_goal ∧ c = c_goal ∧ c_{-1} = gray}
- **Possible observations:** Obs := P × C
- **Observation function:** O(pos, c, c_{-1}) := (pos, c)

We omit $\mathcal{s₀}$ from $\mathcal{M}$ as it is level-specific; $\mathcal{M}$ encodes the invariant causal structure of the game, and correct solution across instantiations constitutes evidence of its induction by the player.

**<ins>Locus:</ins>** <br>
Endogenous (generated from within the agent).

**<ins>Latencies:</ins>** <br>
In Puzzle A, `prev_color` (or `c_{-1}`) is latent. The player observes the current position and color **(pos,c)** but not `c_{-1}`, despite `c_{-1}` determining win eligibility. Any states sharing **(pos, c)** are observationally equivalent under observation function ***O*** yet distinct under final states ***F***. In short, the player observes their current color, but not their previous color, despite the requirement for the previous color to equal gray in the final state.

<!-- State space: $S = \text{Grid} \times \text{Colors} \times \text{Colors}$, encoding position and a two-step color history $(pos, c, c')$, where $c'$ (*previous color*) is latent -->

<!-- Transition:** entering a color tile $k$ updates $(pos, c, c') \rightarrow (pos', k, c)$ , i.e., stepping on a color tile shifts `prev_color` ← `current_color`, `current_color` ← `tile_color` -->

<!--Win: $\text{adjacent}(pos, goal) \wedge c = c_{goal} \wedge c' = \text{gray}$, i.e., adjacent to goal AND `current_color` = `goal_color` AND `prev_color` = gray -->

### Pseudo Code:
```python
class MechanicsA:
    def __init__(level):
        avatar_color_history = [level.starting_color]  # predetermined starting color per level
        goal_tile = level.goal_tile  # fixed, does NOT change avatar color
    
    on_input(direction):
        if direction in (UP, DOWN, LEFT, RIGHT):
            move(avatar, direction)  # no movement restraints
    
    on_avatar_enter(tile):
        if FX_tile.type == 'color_changing':
            avatar_color_history.append(tile.color)  # avatar takes on peripheral tile's fixed color    

def WinCondition: 
    adjacent_tiles = [above(goal_tile), below(goal_tile), left_of(goal_tile), right_of(goal_tile)]
        
    if avatar in adjacent_tiles:
        if avatar_color_history[-1] == goal_tile.color:
            if avatar_color_history[-2] == GRAY:
                return level_complete()
            else:
                return
```
<br>
<br>

## Puzzle B:
Formal specifications and transition function coming soon.

<!--NOTE: "dimension is the latent variable, and the tile functions are hidden obligations that are only partially resolvable because of dim's latency" -->

<!--
**Latent state:** `current_dimension`

**Locus:** exogenous (generated from outside the agent, i.e. environment)

<details>
  <summary>Define the transition function</summary>
<br>
  
Puzzle B is formally characterized as a partially observable, deterministic finite labeled transition system $\mathcal{M} = (S, A, \delta, s_0, F)$: <br>

- **State:** $S = \text{Grid} \times \text{Colors} \times \text{Axes} \times \text{Dimensions} \times \text{TileStates}$,
  where *current_dimension* ∈ $\\{D1, D2\\}$ is latent
- **Actions:** $A = \{\uparrow, \downarrow, \leftarrow, \rightarrow\}$, filtered by `allowed_axes`
- **Transition:** dotted frame tiles apply $f$($tile$, *current_dimension*) ∈ {direction_change, color_change, empty}, i.e, <br>
the dotted frames apply a dimension-dependent function in {direction_change, color_change, empty}
- **Win:** entering_goal($pos$)∧color=c<sub>$goal$</sub> , i.e., <br>
`entering_goal`(pos) AND `avatar_color` = `goal_color`)</small>
</details>
-->

### Pseudo Code:

```python
class MechanicsB:
    def __init__(level):
        allowed_axes = level.starting_axes          # horizontal or vertical, predetermined per level
        current_dimension = level.starting_dimension  # D1 or D2, predetermined per level

    def on_input(direction):

            if allowed_axes == 'horizontal':
                if direction in (LEFT, RIGHT):
                    move(avatar, direction)
                else:
                    ignore_input()
            
            elif allowed_axes == 'vertical':
                if direction in (UP, DOWN):
                    move(avatar, direction)
                else:
                    ignore_input()

    def on_FX_tile_enter(tile):

            if FX_tile.type == 'dimension_toggle':
                if current_dimension == 'D1':
                    current_dimension = 'D2'
                elif current_dimension == 'D2':
                    current_dimension = 'D1'
            
            elif FX_tile.type == 'dotted_frame':
                FX_tile.current_function = FX_tile.get_function(current_dimension)  # lookup function in current dimension

                if FX_tile.current_function == 'direction_change':
                    if allowed_axes == 'horizontal':
                        allowed_axes = 'vertical'
                    elif allowed_axes == 'vertical':
                        allowed_axes = 'horizontal'
                
                elif FX_tile.current_function == 'color_change':
                    avatar.color = FX_tile.current_color
                    FX_tile.current_color_index = (FX_tile.current_color_index + 1) % len(FX_tile.color_cycle)
                    FX_tile.current_color = FX_tile.color_cycle[FX_tile.current_color_index]
                
                elif FX_tile.current_function == 'empty':
                    return  # tile does not exist in this dimension; not visible to player

    def win_condition():
        while piece_moving:
            if entering_goal_box:
                if avatar_color == goal_frame_color:
                    return level_complete()
                else:
                    return

```


**Latent state:** `current_dimension`

**Locus:** exogenous (generated from outside the agent, i.e. environment)

<details>
  <summary>Define the transition function</summary>
<br>

Puzzle B is formally characterized as a partially observable, deterministic, finite labeled transition system
$\mathcal{M} = (S, A, \delta, s_0, F, \Omega, O)$, instantiated per level by fixed parameters $\mathcal{L}$.

**Level parameters $\mathcal{L}$ (static)**

- $G \subset \mathbb{Z}^2$: walkable cells; $g \in G$: goal cell; $c_{goal} \in C$: goal frame color
- $T_{tog} \subset G$: dimension-toggle tiles; $T_{dot} \subset G$: dotted-frame tiles (disjoint, and neither contains $g$)
- $\varphi : T_{dot} \times D \to \lbrace \mathrm{dir}, \mathrm{col}, \varnothing \rbrace$: the function of each dotted frame in each dimension (**hidden from the agent**)
- $\kappa_t = (\kappa_t[0], \dots, \kappa_t[n_t - 1]) \in C^{n_t}$: the color cycle of tile $t \in T_{dot}$

**State:** $s = (p, c, x, d, k) \in S = G \times C \times X \times D \times K$

- $p \in G$: avatar position; $c \in C$: avatar color
- $x \in X = \lbrace H, V \rbrace$: `allowed_axes`, with $\bar{H} = V$, $\bar{V} = H$
- $d \in D = \lbrace D1, D2 \rbrace$: `current_dimension` (**latent**), with $\bar{D1} = D2$, $\bar{D2} = D1$
- $k = (k_t)_{t \in T_{dot}} \in K = \prod_{t} \mathbb{Z}_{n_t}$: current color-cycle index of each dotted frame
- $s_0 = (p_0, c_0, x_0, d_0, k_0)$, all predetermined per level

**Actions:** $A = \lbrace \uparrow, \downarrow, \leftarrow, \rightarrow \rbrace$, with enabled set
$En(H) = \lbrace \leftarrow, \rightarrow \rbrace$, $En(V) = \lbrace \uparrow, \downarrow \rbrace$

**Transition:** $\delta : S \times A \to S$. Let $p' = \mathrm{move}(p, a)$. Then

```math
\delta\big((p,c,x,d,k),\,a\big) =
\begin{cases}
(p,c,x,d,k) & \text{if } a \notin En(x) \quad \text{(input ignored)} \\
(p,c,x,d,k) & \text{if } p' = p \quad \text{(blocked; no tile is entered)} \\
\big(p',\ \mathrm{fx}_{p'}(c,x,d,k)\big) & \text{otherwise}
\end{cases}
```

where the tile effect on entering $p'$ is

```math
\mathrm{fx}_{t}(c,x,d,k) =
\begin{cases}
(c,\ x,\ \bar{d},\ k) & t \in T_{tog} \\
(c,\ \bar{x},\ d,\ k) & t \in T_{dot},\ \varphi(t,d) = \mathrm{dir} \\
\big(\kappa_t[k_t],\ x,\ d,\ k[t \mapsto (k_t + 1) \bmod n_t]\big) & t \in T_{dot},\ \varphi(t,d) = \mathrm{col} \\
(c,\ x,\ d,\ k) & \text{otherwise (plain cell, or } \varphi(t,d) = \varnothing)
\end{cases}
```

$\varphi$ is evaluated at the pre-transition $d$; the avatar takes the tile's current color *before* the cycle index advances.

**Win:** $F = \lbrace (p,c,x,d,k) \in S : p = g \wedge c = c_{goal} \rbrace$, absorbing. <br>
Entering $g$ with $c \neq c_{goal}$ is an ordinary move with no effect. Because $c$ changes only on entering a dotted frame and $g \notin T_{dot}$,
$s \in F$ is equivalent to `entering_goal`(pos) AND `avatar_color` = `goal_color`.

**Observation:** $O : S \to \Omega$, $\ O(p,c,x,d,k) = \big(p,\ c,\ x,\ \mathrm{Vis}(d)\big)$, where
$\mathrm{Vis}(d) = \lbrace t \in T_{dot} : \varphi(t,d) \neq \varnothing \rbrace$ is the set of dotted frames rendered in the current dimension.
Neither $d$ nor $\varphi$ is observed directly.

**Consequence of latency:** the agent holds a belief $b \subseteq D$ over the dimension. The effect of entering a dotted frame $t$ is
predictable only when $\varphi(t,\cdot)$ is constant on $b$; otherwise the tile's function is an obligation that is resolved only by entering it
(or by an observation that separates $D1$ from $D2$, e.g. $\mathrm{Vis}(D1) \neq \mathrm{Vis}(D2)$).
</details>
