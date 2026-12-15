"""Export the tabular display values, definitions and numbering for both article assemblies."""
import argparse,csv,re,json
from pathlib import Path
from display_data import Study
from display_catalogue import FIGURES,JOURNAL_F,JOURNAL_T,TABLE_ORDER,tables

def clear(value):
    return str(value).replace('$','').replace(r'\pm',' ± ').replace(r'\to','→').replace(r'\Delta','Δ').replace(r'\%','%').replace(r'\alpha','α').replace('--','–').replace('~',' ')

def export(summaries,output):
    output.mkdir(parents=True,exist_ok=True)
    s=Study(summaries);s.export(output)
    catalog=tables(s,summaries);index=[]
    for kind,keys,main,offset in [('Figure',list(FIGURES),JOURNAL_F,0),('Table',TABLE_ORDER,JOURNAL_T,12)]:
        other=[k for k in keys if k not in main]
        for i,k in enumerate(keys,1):
            publication=str(main.index(k)+1) if k in main else 'S'+str(offset+other.index(k)+1)
            title=FIGURES[k][0] if kind=='Figure' else catalog[k]['title']
            index.append([kind,i,publication,k,clear(title)])
            if kind=='Table':
                t=catalog[k]
                with (output/f'table_{i:02d}_{k}.csv').open('w',encoding='utf-8',newline='') as fh:
                    wr=csv.writer(fh);wr.writerow(list(map(clear,t['columns'])))
                    wr.writerows([list(map(clear,row)) for row in t['rows']])
    with (output/'display_index.csv').open('w',encoding='utf-8',newline='') as fh:
        wr=csv.writer(fh);wr.writerow(['type','integrated_number','submission_number','identifier','title']);wr.writerows(index)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('summaries',type=Path);p.add_argument('output',type=Path)
    arg=p.parse_args();export(arg.summaries,arg.output)
