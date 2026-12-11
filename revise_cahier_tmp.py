from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
import subprocess, tempfile, os

PATH=Path(r'C:\Users\ycode\Desktop\Youcode\sprint 4\E-Commerce\Cahier_des_charges_Assistant_IA_Debogage_Python.docx')
DOT=Path(r'C:\Program Files\Graphviz\bin\dot.exe')
NAVY='18324B'; BLUE='246B8E'; TEXT='24313A'; PALE='F1F6F8'; MUTED='5D6B73'
doc=Document(PATH)

def setcell(cell,text,head=False,fs=8):
    cell.text=str(text); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for p in cell.paragraphs:
        p.paragraph_format.space_before=Pt(1); p.paragraph_format.space_after=Pt(1)
        for r in p.runs:
            r.font.name='Aptos'; r.font.size=Pt(fs)
            if head: r.bold=True; r.font.color.rgb=RGBColor(255,255,255)
            else: r.font.color.rgb=RGBColor.from_string(TEXT)
    if head:
        shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),NAVY); cell._tc.get_or_add_tcPr().append(shd)
    else:
        shd=OxmlElement('w:shd'); shd.set(qn('w:fill'),PALE); cell._tc.get_or_add_tcPr().append(shd)

def append_table(headers,rows,widths,fs=8):
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.autofit=False
    for c,w in zip(t.columns,widths): c.width=Inches(w)
    for i,x in enumerate(headers): setcell(t.rows[0].cells[i],x,True,fs)
    tr=OxmlElement('w:tblHeader'); tr.set(qn('w:val'),'true'); t.rows[0]._tr.get_or_add_trPr().append(tr)
    for n,row in enumerate(rows):
        cells=t.add_row().cells
        for i,(c,w,x) in enumerate(zip(cells,widths,row)):
            c.width=Inches(w); setcell(c,x,False,fs)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

def heading(text,level=1):
    p=doc.add_paragraph(text,style=f'Heading {level}'); p.paragraph_format.keep_with_next=True; return p
def paragraph(text,fs=None):
    p=doc.add_paragraph(text)
    if fs:
        for r in p.runs: r.font.size=Pt(fs)
    return p

# Update version references and make the technical choices concrete.
for section in doc.sections:
    for p in section.footer.paragraphs:
        for r in p.runs: r.text=r.text.replace('Version 1.0','Version 1.1')
for t in doc.tables:
    if len(t.rows)>=5 and t.rows[0].cells[0].text.strip()=='Cadre':
        setcell(t.rows[5].cells[1],'1.1 · 08/12/2026')
    if len(t.rows)>=6 and t.rows[0].cells[0].text.strip()=='Couche':
        setcell(t.rows[3].cells[1],'Qwen 14B local via Ollama (prototype de compatibilité à réaliser); classifieur scikit-learn TF-IDF + régression logistique; MLflow.')
        setcell(t.rows[4].cells[1],'Corpus versionné, embeddings locaux, FAISS pour l’index; outil de recherche appelé par le workflow.')
        setcell(t.rows[5].cells[1],'Scripts ETL et un DAG Airflow minimal pour collecte, préparation et indexation.')
        setcell(t.rows[6].cells[1],'Docker, GitHub Actions, tests, Prometheus/Grafana; Evidently pour l’analyse du drift, avec les limites du volume documentées.')

# Replace the open-ended evaluation table with measurable project targets.
eval_table=next(t for t in doc.tables if t.rows[0].cells[0].text.strip()=='Volet')
eval_rows=[
('Classifieur','5 catégories; corpus cible 400 exemples équilibrés (minimum 250); macro-F1 cible ≥ 0,70 sur jeu tenu à part et supérieur à la baseline majoritaire. Rapporter aussi la baseline à règles.'),
('RAG','Jeu de 30 questions de référence; Recall@3 cible ≥ 80 % (au moins un passage jugé pertinent parmi les trois premiers). Conserver les jugements et les URL.'),
('Correctifs','Exécuter les tests de référence des 40 tâches QuixBugs dans un conteneur jetable; publier le nombre de tâches corrigées et les tests réussis, sans seuil de réussite promis.'),
('Multi-agents','Comparer 30 demandes identiques avec le flux à quatre agents et une baseline simple; rapporter qualité de correction, appui documentaire et latence médiane.'),
('Application','10 scénarios de bout en bout automatisés; 10/10 doivent produire une réponse structurée ou une erreur contrôlée. CI verte; couverture cible ≥ 70 % du cœur API/orchestration.'),
('Sécurité','Aucune exécution du code utilisateur; aucun code/trace dans les journaux pour 10 soumissions de vérification; authentification requise sur les routes privées.')]
for row in list(eval_table.rows)[1:]: eval_table._tbl.remove(row._tr)
for row in eval_rows:
    cells=eval_table.add_row().cells
    setcell(cells[0],row[0],False,7.5); setcell(cells[1],row[1],False,7.5)
paragraph('Les seuils du classifieur et du RAG sont des objectifs de projet, à confirmer après le pilote. Si un seuil n’est pas atteint, le rapport doit publier le résultat réel, analyser la cause et préciser la solution de repli; aucun résultat ne sera présenté comme garanti.',8.5)

# Replace the phase-only schedule with dated milestones.
schedule=next(t for t in doc.tables if t.rows[0].cells[0].text.strip()=='Phase')
schedule.add_column(Inches(1.15))
for i,h in enumerate(['Phase','Charge','Résultat attendu','Période']): setcell(schedule.rows[0].cells[i],h,True,7.2)
milestones=[
('Cadrage, UML, backlog et prototype Qwen','15 h','Cahier v1.1, architecture, 30 exemples pilote, faisabilité Ollama et données.','04–11/12/2026'),
('Données et pipeline','30 h','Corpus versionné, provenance/licences, scripts de préparation et DAG ETL.','12–31/12/2026'),
('Classifieur','30 h','Jeu étiqueté, baseline, modèle entraîné, métriques et suivi MLflow.','01–17/01/2027'),
('RAG et agents','55 h','Index documentaire, outil de recherche, quatre rôles, garde-fous et benchmark.','18/01–14/02/2027'),
('API et interface','45 h','FastAPI sécurisée, OpenAPI et parcours React de bout en bout.','15/02–01/03/2027'),
('Tests, MLOps et sécurité','45 h','Docker, CI/CD, monitoring, rapport de tests et contrôles de confidentialité.','02–15/03/2027'),
('Rapport, démonstration et dépôt','30 h','Rapport, slides, export backlog, répétition et corrections finales.','16–26/03/2027'),
('Total','250 h','Dépôt final au plus tard le 26/03/2027.','04/12/2026–26/03/2027')]
for row in list(schedule.rows)[1:]: schedule._tbl.remove(row._tr)
for row in milestones:
    cells=schedule.add_row().cells
    for i,x in enumerate(row): setcell(cells[i],x,False,7.0)

# Appendix page: actionable data plan and fixed choices.
doc.add_page_break()
heading('17. Plan de données et décisions de conception',1)
paragraph('Le volume d’acquisition ne doit pas bloquer le projet. Le corpus initial combine documentation publique et exemples contrôlés; les cas synthétiques sont marqués et ne seront pas présentés comme des bugs réels. QuixBugs sert d’abord à l’évaluation des correctifs, pas à l’entraînement du classifieur.')
append_table(['Élément','Décision / méthode'],[
('Labels du classifieur','5 catégories de cause: syntaxe/indentation; nom ou import; type ou attribut; index, clé ou valeur; autre/insuffisamment documenté.'),
('Taille visée','400 exemples équilibrés (80 par catégorie); minimum acceptable pour le prototype: 250 (50 par catégorie). Un pilote de 30 exemples vérifie le coût de labellisation.'),
('Origine','Exemples construits à partir des messages et documentations Python; variantes contrôlées; cas BugsInPy sélectionnés si leur extraction/licence reste simple. QuixBugs pour le benchmark de correction.'),
('Format','Code minimal, trace/message, étiquette, cause attendue, lien source ou marqueur synthétique, version et licence.'),
('Qualité','Dédupliquer; faire relire les étiquettes; séparer par famille de modèle/exercice avant de créer des variantes pour limiter les fuites.'),
('Découpage','70 % entraînement, 15 % validation, 15 % test stratifié; gel du test avant réglage du modèle.'),
('Pipeline','Collecter → normaliser → valider les licences → étiqueter → dédupliquer → découper → enregistrer version et logs sans code sensible.')
],[1.55,5.65],7.6)
heading('Choix techniques retenus pour la V1',2)
append_table(['Sujet','Choix de base','Vérification initiale'],[
('Modèle local','Qwen 14B servi par Ollama.','Appel local réussi, tag exact du modèle, format de sortie et temps de réponse mesuré.'),
('Recherche vectorielle','FAISS local; embeddings locaux.','Indexation et top-3 évalués sur les 30 questions.'),
('Orchestration data','Un DAG Airflow limité au pipeline ETL documentaire.','Exécution reproductible et journalisée; ne pas ajouter de DAG sans besoin.'),
('Tool / MCP','Outil de recherche documentaire appelé par les agents; pas de serveur MCP en V1.','Vérifier que l’outil est visible dans les traces et que les sources sont retournées.'),
('Exécution de tests','Code utilisateur jamais exécuté. Tests QuixBugs contrôlés dans un conteneur jetable.','Séparer clairement les fixtures du benchmark et les entrées utilisateur.')
],[1.35,2.7,3.15],7.2)

# UML diagrams with Graphviz; embedded images are temporary build artifacts.
usecase=r'''digraph G {
 graph [rankdir=LR, bgcolor="white", pad="0.12", nodesep="0.3", ranksep="0.45", fontname="Arial", fontsize=12];
 node [fontname="Arial", fontsize=10, color="#246B8E", fontcolor="#18324B"];
 edge [color="#526B78", penwidth=1.1, arrowsize=.7];
 user [shape=plaintext, label="Utilisateur"];
 admin [shape=plaintext, label="Administrateur"];
 subgraph cluster_app { label="Assistant IA de débogage Python"; color="#9BBAC8"; style="rounded"; fontname="Arial"; fontsize=11; fontcolor="#18324B";
  submit [shape=ellipse,label="Soumettre code\net trace"];
  diagnose [shape=ellipse,label="Consulter diagnostic\net correction"];
  sources [shape=ellipse,label="Vérifier les\nsources RAG"];
  feedback [shape=ellipse,label="Donner un retour\nfacultatif"];
  manage [shape=ellipse,label="Gérer corpus et\nversions modèles"];
  metrics [shape=ellipse,label="Consulter métriques\net logs minimisés"];
 }
 user -> submit; user -> diagnose; user -> sources; user -> feedback; admin -> manage; admin -> metrics;
}'''

sequence='''digraph G { graph [rankdir=TB, bgcolor="white", pad="0.08", nodesep="0.24", ranksep="0.30", splines=ortho];
 node [shape=box, style="rounded,filled", fillcolor="#F1F6F8", color="#246B8E", fontname="Arial", fontsize=9, height=.28, margin=".06,.03"];
 edge [fontname="Arial", fontsize=8, color="#526B78", arrowsize=.65];
 H0 [label="Utilisateur"]; H1 [label="React"]; H2 [label="FastAPI / Orchestrateur"]; H3 [label="Classifieur"]; H4 [label="RAG / FAISS"]; H5 [label="Qwen 14B"];
 {rank=same; H0;H1;H2;H3;H4;H5;}
'''
actors=['U','R','A','C','D','Q']
for i in range(11):
    sequence+=' {rank=same; '+';'.join(f'{a}{i} [label="", shape=point, width=.035, height=.035, color="#A8B7BF"]' for a in actors)+';}\n'
for a in actors:
    sequence+=f' H{actors.index(a)} -> {a}0 [style=invis, weight=10];\n'
    for i in range(10): sequence+=f' {a}{i} -> {a}{i+1} [style=dashed, arrowhead=none, color="#A8B7BF", weight=5];\n'
messages=[(0,1,'Code + traceback'),(1,2,'POST /debug'),(2,3,'Classer la demande'),(2,4,'Rechercher top-3'),(4,2,'Passages + URL'),(2,5,'Enquête, proposition, revue'),(5,2,'Résultat structuré'),(2,1,'Diagnostic + sources'),(1,0,'Afficher la réponse')]
for i,(s,d,label) in enumerate(messages): sequence+=f' {actors[s]}{i} -> {actors[d]}{i} [label="{label}", constraint=false];\n'
sequence+='}'

classdot=r'''digraph G { graph [rankdir=LR, bgcolor="white", pad="0.12", nodesep="0.35", ranksep="0.55"];
 node [shape=record, style="filled", fillcolor="#F1F6F8", color="#246B8E", fontname="Arial", fontsize=9, fontcolor="#18324B"];
 edge [fontname="Arial", fontsize=8, color="#526B78", arrowsize=.65];
 Req [label="{DebugRequest|+ code : str\l+ traceback : str\l+ question : str?\l+ language : Python\l}"];
 Or [label="{DebugOrchestrator|+ run(request)\l+ validate()\l}"];
 Cl [label="{ClassifierService|+ predict(request)\l+ category\l+ confidence\l}"];
 Rt [label="{RetrievalTool|+ search(query)\l+ top_k : int\l}"];
 Ag [label="{AgentResult|+ role : str\l+ content : str\l+ evidence : list\l}"];
 Di [label="{Diagnosis|+ summary : str\l+ suggested_fix : str\l+ limitations : str\l}"];
 Req -> Or [label="submitted to"]; Or -> Cl [label="classifies"]; Or -> Rt [label="retrieves evidence"]; Or -> Ag [label="coordinates 4 roles"]; Ag -> Di [label="reviewed into"];
}'''

def render(dot,fmt,path):
    proc=subprocess.run([str(DOT),'-T'+fmt,'-o',str(path)],input=dot.encode('utf-8'),capture_output=True)
    if proc.returncode: raise RuntimeError(proc.stderr.decode('utf-8','replace'))

doc.add_page_break()
heading('18. Modélisation UML',1)
paragraph('Ces diagrammes décrivent le périmètre de la V1. Ils pourront être détaillés pendant l’implémentation, sans modifier les exigences fonctionnelles.',8.5)
with tempfile.TemporaryDirectory() as tmp:
    tmp=Path(tmp)
    u=tmp/'usecase.png'; s=tmp/'sequence.png'; c=tmp/'classes.png'
    render(usecase,'png',u); render(sequence,'png',s); render(classdot,'png',c)
    heading('Cas d’utilisation',2); doc.add_picture(str(u),width=Inches(6.95))
    heading('Séquence principale',2); doc.add_picture(str(s),width=Inches(6.95))
    heading('Classes du domaine',2); doc.add_picture(str(c),width=Inches(6.95))

doc.core_properties.title='Cahier des charges - Assistant intelligent de débogage Python'
doc.core_properties.subject='Projet fil rouge YouCode · Version 1.1'
doc.core_properties.author=''
doc.save(PATH)
print(PATH)
