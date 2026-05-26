"""Conformal calibration methods evaluated in the paper.

* ``split_cp``   -- split conformal prediction (Vovk, Gammerman and Shafer, 2005).
* ``mmcp``       -- meteorology-Mondrian conformal (3-D and 4-D, episode-conditioned).
* ``gcc``        -- conditional-guarantee conformal (Gibbs, Cherian and Candes, 2025).
* ``batchmvp``   -- batch multivalid prediction (Jung et al., 2023).
* ``candidates`` -- the four bespoke episode-targeted candidates A-D.

All deployable methods are bounded by the proxy-purity ceiling 1 - alpha/pi (see ``theory``).
"""
