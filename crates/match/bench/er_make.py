"""Builds the four Leipzig entity-resolution sets as bench tasks.

python er_make.py LEIPZIG_DIR OUT_DIR

LEIPZIG_DIR holds the unzipped DBLP-ACM, DBLP-Scholar, Abt-Buy and
Amazon-GoogleProducts folders. Writes OUT_DIR/<task>/{a,b,truth}.csv.
"""
import pandas as pd, os, sys
L, O = sys.argv[1], sys.argv[2]
sets={"dblp_acm":("DBLP-ACM/DBLP2.csv","DBLP-ACM/ACM.csv","DBLP-ACM/DBLP-ACM_perfectMapping.csv"),
 "dblp_scholar":("DBLP-Scholar/DBLP1.csv","DBLP-Scholar/Scholar.csv","DBLP-Scholar/DBLP-Scholar_perfectMapping.csv"),
 "abt_buy":("Abt-Buy/Abt.csv","Abt-Buy/Buy.csv","Abt-Buy/abt_buy_perfectMapping.csv"),
 "amazon_google":("Amazon-GoogleProducts/Amazon.csv","Amazon-GoogleProducts/GoogleProducts.csv","Amazon-GoogleProducts/Amzon_GoogleProducts_perfectMapping.csv")}
rd=lambda f: (lambda x: x.rename(columns={x.columns[0]:"id"}))(pd.read_csv(os.path.join(L,f),dtype=str,keep_default_na=False,encoding="latin-1"))
for k,(fa,fb,fm) in sets.items():
    a,b,m=rd(fa),rd(fb),rd(fm); d=os.path.join(O,k); os.makedirs(d,exist_ok=True)
    ia={v:i for i,v in enumerate(a.id)}; ib={v:i for i,v in enumerate(b.id)}
    c0,c1=m.columns[:2]; m=m[m[c0].isin(ia)&m[c1].isin(ib)]
    # name column first after id; id kept (it never joins the other side)
    a.drop(columns=["id"]).to_csv(d+"/a.csv",index=False); b.drop(columns=["id"]).to_csv(d+"/b.csv",index=False)
    pd.DataFrame({"a_row":m[c0].map(ia),"b_row":m[c1].map(ib)}).to_csv(d+"/truth.csv",index=False)
    print(k,len(a),len(b),"truth",len(m),"| A cols",list(a.columns[1:]),"| B cols",list(b.columns[1:]))
