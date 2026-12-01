"""Split the two-group comparison workbooks into one workbook per group.
Usage: python split_groups.py [group ...]   (default: all four)"""
import sys, pandas as pd
JOBS = {  # output file: (source workbook, treatment label)
    "ramazzottius": ("exemplaris_v_ramazzottius.xlsx", "ramazzottius"),
    "juveniles":    ("adults_v_juveniles.xlsx", "juvenile"),
    "controls":     ("control_v_disulfiram.xlsx", "control"),
    "disulfiram":   ("control_v_disulfiram.xlsx", "disulfiram"),
}
for name in (sys.argv[1:] or JOBS):
    src, lab = JOBS[name]
    sheets = pd.read_excel(src, sheet_name=None)
    with pd.ExcelWriter(f"{name}.xlsx", engine="openpyxl") as w:
        for s, d in sheets.items():
            d[d["treatment"] == lab].to_excel(w, sheet_name=s, index=False)
    print(name, {s: int((d["treatment"] == lab).sum()) for s, d in sheets.items()})
