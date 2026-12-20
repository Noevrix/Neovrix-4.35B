"""Train the four Quant IV stages from one user-provided Classic v6 snapshot."""
from quant import n8_quant as base

def main():
    n=base.SNAPSHOT
    data=base.ROOT/'data'/'numerai8'/str(n)
    for name in ['features.json','train.parquet','validation.parquet','live.parquet','live_example_preds.csv']:
        if not (data/name).is_file():
            raise FileNotFoundError(data/name)
    if (base.ROOT/'交付'/'Neovrix Quant'/str(n)).exists():
        raise FileExistsError('Refusing to overwrite an existing fit. Choose a fresh NEOVRIX_HOME.')
    from quant import n9_quant,n11_quant,n12_quant
    base.run(n)
    n9_quant.run9()
    n11_quant.run11()
    n12_quant.run12()

if __name__=='__main__':main()
