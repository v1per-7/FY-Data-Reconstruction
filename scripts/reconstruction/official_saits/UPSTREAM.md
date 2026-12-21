# Upstream SAITS code

Repository: https://github.com/WenjieDu/SAITS

Commit: 660b87f19c1277065f314f24134f646229e89ca9

Copied modeling/saits.py, modeling/layers.py, and LICENSE. Only imports in saits.py were made package-relative. utils.py contains only the original masked_mae_cal to avoid unnecessary dependencies. The SAITS architecture is unchanged. Project-specific training is in fy3c_saits_training.py, outside this package.
