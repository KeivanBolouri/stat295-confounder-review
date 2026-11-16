"""Compile the course report; no simulations or statistical fits are run."""
from pathlib import Path
import os
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]

def main():
    env=os.environ.copy()
    # Optional fallback for the original authoring workspace; normal TeX
    # installations use their own defaults when this directory is absent.
    local=Path('/workspace/scratch/38ea19e84928/tmp/journal_build/texmf-var')
    if (local/'web2c/pdftex/pdflatex.fmt').exists():
        env.update(TEXMF='{'+str(local)+',/etc/texmf,/usr/share/texmf,/usr/share/texlive/texmf-dist}',
                   TEXMFVAR=str(local),TEXMFCONFIG=str(local.parent/'texmf-config'))
    commands=[
        ['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],
        ['bibtex','manuscript'],
        ['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],
        ['pdflatex','-interaction=nonstopmode','-halt-on-error','manuscript.tex'],
    ]
    for cmd in commands:
        result=subprocess.run(cmd,cwd=ROOT/'report',env=env,capture_output=True,text=True)
        print(cmd[0],result.returncode,result.stdout[-1100:])
        result.check_returncode()
    shutil.copy2(ROOT/'report/manuscript.pdf',ROOT/'STAT295_Final_Report.pdf')
    print('Compiled STAT295_Final_Report.pdf')

if __name__=='__main__':
    main()
