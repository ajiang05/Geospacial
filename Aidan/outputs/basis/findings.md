# Cash basis and barge freight

Sample requested: 2012-01-01 through 2026-12-02 (exclusive).

Basis = USDA inland cash bid minus its paired, contemporaneously reported futures price.
Contract-switch weeks are excluded from changes. No future realized price is used.

- Illinois_Corn, association, freight lead 0 weeks: coefficient -0.00299 USD/bushel per USD/ton, 95% interval [-0.00497, -0.00102], HAC p=0.0030, adjusted q=0.0150.
- Illinois_Corn, association, freight lead 2 weeks: coefficient -0.00036 USD/bushel per USD/ton, 95% interval [-0.00228, 0.00156], HAC p=0.7130, adjusted q=0.7922.
- Illinois_Corn, association, freight lead 3 weeks: coefficient -0.00172 USD/bushel per USD/ton, 95% interval [-0.00352, 0.00007], HAC p=0.0592, adjusted q=0.1585.
- Illinois_Corn, holdout, freight lead 2 weeks: coefficient -0.00154 USD/bushel per USD/ton, 95% interval [-0.00462, 0.00153], HAC p=0.3257, adjusted q=0.4652. Holdout incremental R²=-0.45%.
- Illinois_Corn, holdout, freight lead 3 weeks: coefficient -0.00145 USD/bushel per USD/ton, 95% interval [-0.00417, 0.00127], HAC p=0.2972, adjusted q=0.4652. Holdout incremental R²=0.46%.
- Illinois_Soybeans, association, freight lead 0 weeks: coefficient -0.00936 USD/bushel per USD/ton, 95% interval [-0.01434, -0.00437], HAC p=0.0002, adjusted q=0.0024.
- Illinois_Soybeans, association, freight lead 2 weeks: coefficient -0.00362 USD/bushel per USD/ton, 95% interval [-0.00743, 0.00020], HAC p=0.0634, adjusted q=0.1585.
- Illinois_Soybeans, association, freight lead 3 weeks: coefficient 0.00150 USD/bushel per USD/ton, 95% interval [-0.00474, 0.00774], HAC p=0.6375, adjusted q=0.7922.
- Illinois_Soybeans, holdout, freight lead 2 weeks: coefficient -0.00536 USD/bushel per USD/ton, 95% interval [-0.01177, 0.00105], HAC p=0.1012, adjusted q=0.2024. Holdout incremental R²=-0.07%.
- Illinois_Soybeans, holdout, freight lead 3 weeks: coefficient 0.00085 USD/bushel per USD/ton, 95% interval [-0.00552, 0.00722], HAC p=0.7939, adjusted q=0.7939. Holdout incremental R²=0.20%.

Interpretation: a negative coefficient means higher freight is associated with weaker inland basis.
Associations do not establish causality. Forecasts use assumed release buffers, not verified historical vintages.
Check data_audit.csv for missing prices, inconsistent basis identities, and invalid contract-month labels.
