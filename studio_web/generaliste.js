'use strict';
// Poids des domaines, puis poids relatifs des sources au sein de chaque domaine.
const domainesSynchro=[
  ['Français',30,[
    ['Web français','HuggingFaceFW/fineweb-2:fra_Latn:text',12],
    ['Encyclopédie FR','wikimedia/wikipedia:20231101.fr:text',6],
    ['Récits variés','Thomslionel/french_stories:default:text',8],
    ['Littérature','rayml/french_gutenberg:default:content',4]]],
  ['Anglais',20,[
    ['Éducation EN','HuggingFaceFW/fineweb-edu:sample-10BT:text',12],
    ['Encyclopédie EN','wikimedia/wikipedia:20231101.en:text',5],
    ['Histoires EN','HuggingFaceTB/cosmopedia:stories:text',3]]],
  ['Autres langues',10,[
    ['Espagnol','spa_Latn',2],['Allemand','deu_Latn',1.5],['Italien','ita_Latn',1],
    ['Portugais','por_Latn',1],['Chinois','cmn_Hani',1.5],['Arabe','arb_Arab',1],
    ['Russe','rus_Cyrl',1],['Japonais','jpn_Jpan',1]
  ].map(([nom,id,p])=>[nom,'HuggingFaceFW/fineweb-2:'+id+':text',p])],
  ['Programmation',15,[
    ['Python · fichiers','python',16],['C','c',7],['C++','c++',10],['JavaScript','javascript',8],['TypeScript','typescript',7],
    ['Java','java',10],['Rust · fichiers','rust',7],['C#','c-sharp',7],['SQL','sql',6],['Go','go',5],
    ['Shell','shell',2.5],['PowerShell','powershell',1.5],['HTML','html',2],['CSS','css',2],
    ['PHP','php',3],['Kotlin','kotlin',1],['CUDA','cuda',1],['Markdown','markdown',1],['XSLT · XML','xslt',0]
  ].map(([nom,id,p])=>[nom,'bigcode/the-stack-smol-xl:'+id+':content',p]).concat([
    ['Python · modifications commentées','bigcode/commitpackft:python:correction',2],
    ['Rust · modifications commentées','bigcode/commitpackft:rust:correction',1],
    ['Python · exercices et tests unitaires','google-research-datasets/mbpp:full:code+tests',0]
  ])],
  ['Mathématiques',8,[
    ['Exercices résolus','nvidia/OpenMathInstruct-2:default:problem+generated_solution',5],
    ['Textes mathématiques','HuggingFaceTB/cosmopedia:auto_math_text:text',3]]],
  ['Sciences et technique',7,[
    ['Manuels OpenStax','HuggingFaceTB/cosmopedia:openstax:text',3],
    ['Cours Khan Academy','HuggingFaceTB/cosmopedia:khanacademy:text',2],
    ['Cours Stanford','HuggingFaceTB/cosmopedia:stanford:text',2]]],
  ['Raisonnement',5,[
    ['Contraintes et consignes','HuggingFaceTB/smoltalk:smol-constraints:messages',2],
    ['Démonstrations et calcul','HuggingFaceTB/smoltalk:numina-cot-100k:messages',3]]],
  ['Dialogue et explications',5,[
    ['Conversations','HuggingFaceTB/smoltalk:everyday-conversations:messages',2],
    ['Explications pratiques','HuggingFaceTB/cosmopedia:wikihow:text',1],
    ['Assistance au développement','HuggingFaceTB/smoltalk:self-oss-instruct:messages',1],
    ['Appels d’API structurés','HuggingFaceTB/smoltalk:apigen-80k:messages',1]]]
];
const indexGeneraliste=new Map(domainesSynchro.flatMap(([g,,src])=>src.map(([nom,s])=>[s,{g,nom}])));
function composerDomaines(groupes){
  const lignes=[];
  for(const [g,masse,sources] of groupes){
    if(!masse)continue;
    const total=sources.reduce((v,s)=>v+s[2],0);
    if(!(total>0))throw Error('Ajoute une source ou mets le poids du domaine à zéro · '+g);
    for(const [,s,w] of sources)if(w>0)lignes.push(s+'='+Number((w*masse/total).toPrecision(10)));
  }
  if(!lignes.length)throw Error('Conserve au moins un domaine.');
  return lignes.join(', ');
}
const recetteGeneraliste=composerDomaines(domainesSynchro);
function resumeDomaines(noms,poids,volume){
  if(!noms.some(s=>indexGeneraliste.has(s)))return '';
  const groupes=new Map();
  noms.forEach((s,i)=>{
    const g=indexGeneraliste.get(s)?.g||'Hors catalogue';
    groupes.set(g,(groupes.get(g)||0)+poids[i]);
  });
  return [...groupes].map(([g,p])=>'<div style="display:grid;grid-template-columns:1.6fr 1fr 1fr;gap:8px;align-items:center;margin:6px 0"><span>'+esc(g)+'</span><meter style="width:100%" min="0" max="1" value="'+p+'"></meter><span>'+n(100*p)+' %'+(volume!=null?' · '+n(Math.round(volume*p)):'')+'</span></div>').join('');
}

function installerSondesDomaines(id){
  const zone=$('sonde-'+id);
  const domaines=['Français','Anglais','Espagnol','Allemand','Italien','Portugais','Chinois','Arabe','Russe','Japonais','Mathématiques','Sciences','Logique','Dialogue','JSON','XML','Markdown','Expressions régulières','SQL','HTML','CSS','Débogage','Python','JavaScript','TypeScript','Java','C','C++','C#','Go','Rust','PHP','Shell','PowerShell','Kotlin','CUDA'];
  zone.innerHTML='<details class="pli"><summary>Langues, code et connaissances · comparer les étages et les experts</summary>'+
    '<p>Le test utilise la dernière sauvegarde '+(id==='live'?'de la source des courbes':'du modèle actif')+'. Choisis une seule compétence pour un contrôle rapide sur le périphérique auxiliaire. Le test complet peut ralentir un entraînement en cours.</p>'+
    '<label>Compétence<select><option value="tous">Toutes · '+domaines.length+' paires</option>'+domaines.map(d=>'<option>'+esc(d)+'</option>').join('')+'</select></label>'+
    '<button type="button" class="subtle">Mesurer les compétences</button><div role="status"></div>'+
    '<p>Chaque paire inverse un indice. L’étage réussit si les deux suites attendues sont mieux classées. Ce test court sonde la prédiction, sans exécuter le code. Une préférence sur deux phrases ne prouve pas la maîtrise du domaine.</p>'+
    '<p>Les barres indiquent la part des sélections dans la dernière couche MoE de chaque étage, sur les amorces seules. Survole une barre pour identifier l’expert. Compare plusieurs domaines avant de conclure à une spécialisation.</p></details>';
  const bouton=zone.querySelector('button'),sortie=zone.querySelector('[role=status]'),choix=zone.querySelector('select');
  bouton.onclick=async()=>{
    bouton.disabled=true;
    try{
      const m=id==='live'?cibleCourbes(telemetrie?.run).modele:unifie.find(x=>x.id===$('models').value);
      if(!m)throw Error('Choisis un modèle sauvegardé ou attends le premier checkpoint.');
      const groupe=choix.value;
      sortie.textContent='Chargement du checkpoint…';
      const job=await api('competences',{auxiliaire:appareilAux(),modele:m.id,serie:'domaines',groupe});
      const result=await suivreJob(job.id,j=>sortie.textContent=j.progression||j.etat);
      if(!result.length)throw Error('Aucun contraste encodable dans cette fenêtre. Vérifie le contexte et le vocabulaire.');
      if(!result[0].charges)throw Error('Redémarre le Studio pour activer les tests par domaine.');
      const groupes=groupe==='tous'?domaines:[groupe];
      sortie.innerHTML='<p><b>'+esc(m.alias||m.nom)+'</b> · '+esc(result[0].appareil||'cpu')+' · pas sélectionné '+n(m.pas)+' · '+result.length+' / '+(groupes.length*2)+' exemples encodés</p>'+
        groupes.map(nom=>{
          const paire=result.filter(r=>r.nom===nom);
          if(paire.length!==2)return '<p>'+esc(nom)+' · paire incomplète, exclue</p>';
          const etages=paire[0].marges.map((_,i)=>'E'+i+' '+paire.filter(r=>r.marges[i]>0).length+'/2');
          return '<details><summary>'+esc(nom)+' · '+etages.join(' · ')+'</summary>'+
            paire.map(r=>'<p style="white-space:pre-wrap">'+esc(r.amorce)+'<b>'+esc(r.attendu)+'</b> · alternative '+esc(r.alternative)+'<br>Marges · '+r.marges.map((v,i)=>'E'+i+' '+(v>0?'+':'')+n(v)).join(' · ')+'</p>').join('')+
            paire[0].charges.map((a,i)=>{
              if(!a.length)return '';
              const compte=a.map((v,j)=>v+paire[1].charges[i][j]),total=compte.reduce((a,b)=>a+b,0);
              if(!total)return '';
              const max=Math.max(...compte);
              return '<small>E'+i+' · '+total+' sélections · expert '+(compte.indexOf(max)+1)+' en tête ('+n(100*max/total)+' %)</small><div style="display:flex;align-items:end;gap:1px;height:46px;margin:6px 0">'+compte.map((v,j)=>'<span style="flex:1;background:#68dac5;height:'+Math.max(3,100*v*compte.length/total/Math.max(2,max*compte.length/total))+'%" title="Expert '+(j+1)+' · '+n(100*v/total)+' %"></span>').join('')+'</div>';
            }).join('')+'</details>';
        }).join('');
    }catch(e){sortie.textContent=e.message;}finally{bouton.disabled=false;}
  };
}
