'use strict';
(()=>{
  const el=k=>$('lib-'+k), f=$('fab-form'), fields=f.elements;
  const tabs=[...document.querySelectorAll('[data-library]')];
  let page='list', exports=[], versions=[], audit=null, job=null, active=false, ticket=0;
  const current=()=>exports.find(x=>x.export===el('select').value);
  const number=x=>new Intl.NumberFormat(document.documentElement.lang).format(x);
  const size=x=>x<1048576?number(Math.ceil(x/1024))+' KiB':number(Math.round(x/104857.6)/10)+' MiB';
  const node=(tag,text)=>{const a=document.createElement(tag);a.textContent=text;return a;};
  function cards(target,values){
    el(target).replaceChildren(...values.map(([label,value])=>{
      const a=document.createElement('article');
      a.append(node('small',label),node('strong',value));return a;
    }));
  }
  function status(text,count=''){
    el('feedback').hidden=!text;
    el('state').textContent=text;el('count').textContent=count;
    el('link').hidden=true;
  }
  function show(next){
    page=next;
    for(const t of tabs)t.setAttribute('aria-pressed',String(t.dataset.library===next));
    el('build').hidden=next!=='build';
    el('choice').hidden=next==='build';
    el('publication').hidden=next!=='share';
    el('actions').hidden=next!=='list'||!current();
    el('tip').hidden=next!=='list'||!current();
    el('import').hidden=next!=='list';
    if(next==='build')sync();
    if(!active)status('');
  }
  function sync(){
    el('name').value=fields.nom.value;
    el('quota').value=fields.nombre.value;
    const count=fields.recette.value.split(',').filter(x=>x.trim()).length;
    el('estimate').replaceChildren(node('strong',number(count)+' × '+number(+fields.nombre.value)+' = '+number(count*fields.nombre.value)+' '),
      node('span','documents au maximum'),node('p','Une partie reste à l’écart pour mesurer les progrès. Le filtre et les sources épuisées peuvent réduire le total.'));
  }
  for(const [id,key] of [['name','nom'],['quota','nombre']]){
    el(id).oninput=()=>{fields[key].value=el(id).value;fields[key].dispatchEvent(new Event('input',{bubbles:true}));};
  }
  f.addEventListener('input',sync);
  f.addEventListener('restaure',sync);
  el('name').addEventListener('change',()=>{el('name').value=fields.nom.value;});
  $('gp-fab-assistant').addEventListener('click',sync);
  function confirm(){
    const repo=el('target').value.trim(), pub=el('visibility').value==='public';
    el('upload').textContent=pub?'Publier pour tous sur Hugging Face':'Envoyer en privé';
    el('upload').disabled=active||!el('version').value||!el('rights').checked||
      !/^[\w.-]+\/[\w.-]+$/.test(repo)||repo!==el('confirm').value.trim()||!el('card').textContent;
  }
  function reset(){
    el('rights').checked=false;el('confirm').value='';confirm();
  }
  async function preview(){
    const id=el('version').value;
    el('card').textContent='';el('summary').replaceChildren();reset();
    if(!id)return;
    const v=await api('corpus/fiche/'+id);
    if(id!==el('version').value)return;
    cards('summary',[['Entraînement',number(v.stats.documents.train)],['Validation',number(v.stats.documents.validation)],
      ['Score moyen',number(v.stats.mean_score)],['Fichiers',number(v.fichiers)],['Volume',size(v.octets)]]);
    el('card').textContent=v.fiche;
  }
  function choose(){
    const x=current();audit=null;
    el('sources').replaceChildren();el('review').hidden=true;
    el('empty').hidden=!!x;el('select').disabled=!x||active;
    el('audit').disabled=!x||!!x.depot||active;
    el('continue').hidden=el('share').hidden=!!x?.depot;
    cards('stats',x?[['Entraînement',number(x.documents.train)],['Validation',number(x.documents.validation)],['Volume',size(x.octets)]]:[]);
    const rows=versions.filter(v=>v.export===x?.export);
    el('version').replaceChildren(...rows.map(v=>new Option(new Date(v.date*1000).toLocaleString()+' · '+size(v.octets)+' · '+v.paquet.slice(0,8),v.paquet)));
    el('send').hidden=!rows.length;
    show(page);preview().catch(e=>status(e.message));
  }
  async function refresh(key){
    const t=++ticket;
    const r=await api('corpus/bibliotheque');
    if(t!==ticket)return;
    const wanted=key||current()?.export;
    exports=r.exports;versions=r.versions;
    el('select').replaceChildren(...exports.map(x=>new Option((x.depot||x.export.split('/')[0])+' · '+new Date(x.date*1000).toLocaleString()+' · '+x.export.split('/')[1].slice(-6),x.export)));
    if(exports.some(x=>x.export===wanted))el('select').value=wanted;
    choose();
  }
  function review(r){
    audit=r;
    el('review').hidden=false;
    const list=el('sources');list.replaceChildren();
    for(const [repo,src] of Object.entries(r.sources)){
      const row=document.createElement('article'), link=node('a',repo+' ↗');
      link.href='https://huggingface.co/datasets/'+repo.split('/').map(encodeURIComponent).join('/');
      link.rel='noopener noreferrer';link.target='_blank';link.setAttribute('translate','no');
      row.append(link,node('span',src.licence+' · '+number(src.nombre)));
      if(src.statut==='review'){
        const label=node('label','Inclure après vérification');
        label.className='check';
        const check=document.createElement('input');check.type='checkbox';check.dataset.repo=repo;
        const notice=document.createElement('textarea');notice.setAttribute('aria-label',link.textContent);notice.rows=3;notice.maxLength=5000;
        notice.placeholder='Crédits et conditions à publier';notice.hidden=true;
        check.onchange=()=>{notice.hidden=!check.checked;if(check.checked)notice.focus();};
        label.prepend(check);row.append(label,notice);
      }else row.append(node('small',({offline:'Exclu · fiche inaccessible',rights:'Exclu · droits par document',unknown:'Exclu · licence absente ou non prise en charge'})[src.statut]));
      list.append(row);
    }
    el('prepare').disabled=!list.querySelector('input');
  }
  function busy(value){
    active=value;
    for(const k of ['refresh','select','audit','prepare','version','download','target','visibility','rights','confirm','upload','from','size','score'])
      el(k).disabled=value;
    el('audit').disabled=value||!current()||!!current().depot;
    el('prepare').disabled=value||!el('sources').querySelector('input');
    for(const field of el('sources').querySelectorAll('input,textarea'))field.disabled=value;
    for(const btn of tabs)btn.disabled=value;
    el('progress').hidden=el('stop').hidden=!value;el('stop').disabled=false;
    el('progress').removeAttribute('value');
    confirm();
  }
  const phases={scan:'Comptage des documents',licenses:'Lecture des fiches de licence',read:'Vérification des textes',parquet:'Création des fichiers Parquet',
    upload:'Envoi des fichiers',verify:'Vérification finale',download:'Téléchargement des partitions'};
  async function follow(task){
    job=task;busy(true);
    try{
      while(true){
        const j=await api('jobs/'+task.id);
        status(phases[j.phase]||'Opération en cours…',j.total?number(j.fait)+' / '+number(j.total):number(j.fait||0));
        if(j.total){el('progress').max=j.total;el('progress').value=j.fait;}
        else el('progress').removeAttribute('value');
        if(!['En attente','En cours'].includes(j.etat)){
          sessionStorage.removeItem('synchro-distribution');
          busy(false);
          if(!j.resultat)throw Error(j.erreur||'Opération interrompue.');
          const r=j.resultat;
          if(task.type==='licences'){review(r);status('Audit terminé. Vérifie les sources avant de les inclure.');}
          if(task.type==='parquet'){await refresh(r.export);status('Version prête sur cette machine. Aucun fichier envoyé.');el('send').scrollIntoView({block:'nearest'});}
          if(task.type==='recuperer'){await refresh(r.export);status('Corpus téléchargé. Vérifie les deux partitions.');}
          if(task.type==='publier'){
            reset();status(r.public?'Dataset public vérifié.':'Dataset privé vérifié.');
            el('link').href='https://huggingface.co/datasets/'+r.depot+'/tree/'+r.revision;
            el('link').hidden=false;
          }
          break;
        }
        await new Promise(resolve=>setTimeout(resolve,1300));
      }
    }finally{busy(false);job=null;}
  }
  async function run(type,data){
    if(active)return;
    busy(true);status('Opération en cours…');
    try{
      const {id}=await api('corpus/'+type,data);
      const task={id,type,export:current()?.export};
      sessionStorage.setItem('synchro-distribution',JSON.stringify(task));
      await follow(task);
    }catch(e){busy(false);status(e.message);}
  }
  for(const t of tabs)t.onclick=()=>{show(t.dataset.library);if(page==='list'&&!active)el('refresh').click();};
  el('refresh').onclick=()=>refresh().catch(e=>status(e.message));
  el('select').onchange=choose;
  el('share').onclick=()=>show('share');
  el('continue').onclick=()=>{
    if(document.body.classList.contains('mode-simple'))$('gp-mode-toggle').click();
    show('build');
    for(const k of ['nombre','seuil'])if(Number.isInteger(current().reglages?.[k]))fields[k].value=current().reglages[k];
    fields.nom.value=current().export.split('/')[0];$('fab-restaurer').click();
    f.scrollIntoView({block:'start'});
  };
  el('use').onclick=()=>{
    if(config().mode==='finetune'||recitsActifs||experienceGradient){status('Quitte le protocole de reprise spécialisé ou le SFT avant d’importer ce corpus de pré-entraînement.');return;}
    utiliserDossier(current().chemin);location.hash='train';allerEtape(2);
  };
  $('lib-open').onclick=async()=>{
    show('list');await refresh();const x=exports.find(x=>x.chemin===$('fab-sortie').textContent);
    if(x){el('select').value=x.export;choose();}
  };
  el('audit').onclick=()=>run('licences',{export:current().export});
  el('prepare').onclick=()=>{
    const sources={};
    for(const check of el('sources').querySelectorAll('input:checked')){
      const notice=check.closest('article').querySelector('textarea').value.trim();
      if(notice.length<8){status('Ajoute les mentions requises pour chaque source sélectionnée.');return;}
      sources[check.dataset.repo]=notice;
    }
    if(!Object.keys(sources).length){status('Sélectionne au moins une source vérifiée.');return;}
    if(el('score').reportValidity())run('parquet',{export:current().export,audit:audit.audit,sources,taille:+el('size').value,seuil:+el('score').value});
  };
  el('download').onclick=()=>run('recuperer',{depot:el('from').value.trim()});
  el('version').onchange=()=>preview().catch(e=>status(e.message));
  el('token').onclick=()=>$('hf-acces').click();
  el('target').oninput=el('visibility').onchange=reset;
  el('rights').onchange=el('confirm').oninput=confirm;
  el('upload').onclick=()=>run('publier',{depot:el('target').value.trim(),paquet:el('version').value,
    public:el('visibility').value==='public',droits:el('rights').checked,confirmation:el('confirm').value.trim()});
  const task=JSON.parse(sessionStorage.getItem('synchro-distribution')||'null');
  refresh(task?.export).then(()=>{
    if(task){show(task.type==='recuperer'?'list':'share');return follow(task);}
    if(!exports.length||!$('fab-stop').hidden)show('build');
  }).catch(e=>{status(e.message);show('build');status(e.message);});
})();
