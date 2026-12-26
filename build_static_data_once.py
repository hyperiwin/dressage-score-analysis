"""OFFLINE-ONLY data conversion; never imported by the Streamlit application.

Reads the historical Dressage_Tests.xlsx once and creates static JSON and CSV.
Requires artifact_tool in the one-time build environment.
"""
import csv
import json
from pathlib import Path
from artifact_tool import Blob, SpreadsheetFile

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'source_workbook'/'Dressage_Tests.xlsx'
OUTPUT=HERE/'data'
OUTPUT.mkdir(parents=True,exist_ok=True)
wb=SpreadsheetFile.import_xlsx(Blob.load(str(SOURCE)))
data={}
records=[]
for i in range(1,24):
    s=wb.worksheets.get_item_at(i)
    name=s.name
    rows=s.get_range('A1:D50').values
    assert rows[0]==['Row','Movement','Coefficient','Brilliance'],(name,rows[0])
    movements=[]
    for row in rows[1:]:
        if not row[0]: continue
        number, title, weight, c=row
        assert isinstance(number,(int,float)) and int(number)==len(movements)+1, (name,row)
        assert int(weight)==weight and weight>0 and c in (0,1),(name,row)
        movements.append({'number':int(number),'name':str(title),'weight':int(weight),'brilliance':int(c)})
    W=sum(m['weight'] for m in movements)
    bright=sum(m['weight']*m['brilliance'] for m in movements)
    entry={'name':name,'movements':movements,'movement_count':len(movements),'total_weight':W,'brilliance_weight':bright,'B':bright/W}
    data[name]=entry
    records.append({'Test':name,'Movements':len(movements),'Total coefficient weight':W,'Brilliance coefficient weight':bright,'B':round(bright/W,12)})
(OUTPUT/'test_definitions.json').write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
with (OUTPUT/'brilliance_factors.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
print('Saved',len(data),'tests; PSG:',data['FEI Prix St Georges']['B'])
