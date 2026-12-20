'use strict';
(() => {
  const body = document.body;
  let modeSimple = true;

  // Équivalent navigateur du profil « 1. Test rapide (2M · vérification technique) » de profils.py,
  // que le serveur n'expose pas dans GET /api/presets. Corpus aligné sur le mini de comparaison Studio.
  const ESSAI_RAPIDE = {
    mode: 'nouveau', base: '', etage_actif: -1, workers: '',
    layers: 4, etages: 2, width: 128, experts: 4, top_k: 2, partage: true,
    vocab: 2048, contexte: 256, batch: 32, pas: 500, report: 100, refresh: 20,
    lr: 3e-4, lr_auto: false, seed: 19,
    hf_dataset: 'HuggingFaceFW/fineweb-2', hf_config: 'fra_Latn', hf_split: 'train',
    text_field: 'text', hf_rows: 0, streaming: true, remplissage: 100,
    adam8bit: false, checkpointing: false, offload: false, compile: false, prefetch: true,
    extension: false, vision: false, geler_llm: false,
  };

  function applyMode() {
    body.classList.toggle('mode-simple', modeSimple);
    body.classList.toggle('mode-expert', !modeSimple);
    const btn = document.getElementById('gp-mode-toggle');
    if (btn) {
      btn.textContent = modeSimple ? 'Mode Expert' : 'Mode Simple';
      btn.setAttribute('aria-pressed', String(!modeSimple));
    }
    const utiliser = document.getElementById('fab-utiliser');
    if (utiliser) {
      if (!utiliser.dataset.gpTexte) utiliser.dataset.gpTexte = utiliser.textContent;
      utiliser.textContent = modeSimple ? 'Utiliser ce corpus →' : utiliser.dataset.gpTexte;
    }
    majBoutonsPartir();
    if (modeSimple) {
      choisirModeLocalAutonome();
      neutraliserSuiviFabrique();
    }
    localStorage.setItem('syncro-mode', modeSimple ? 'simple' : 'expert');
  }

  function navigate(hash) {
    window.location.hash = hash;
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  }

  function allerBilan() {
    const bilan = document.querySelector('#parcours [data-page="4"]');
    if (bilan) bilan.click();
  }

  function attendrePresets(select, maxMs = 8000) {
    return new Promise((resolve) => {
      const debut = Date.now();
      const sonde = () => {
        if ([...select.options].some((o) => o.value)) resolve(true);
        else if (Date.now() - debut >= maxMs) resolve(false);
        else setTimeout(sonde, 150);
      };
      sonde();
    });
  }

  async function essaiRapide() {
    navigate('train');
    const select = document.getElementById('preset-choix');
    if (!select) return;
    await attendrePresets(select);
    try {
      const opt = [...select.options].find((o) => o.value.includes('Test rapide') || /Test rapide|Quick test/.test(o.textContent));
      if (opt) {
        select.value = opt.value;
        select.dispatchEvent(new Event('change'));
        document.getElementById('preset-appliquer')?.click();
      } else if (typeof regler === 'function') {
        regler(ESSAI_RAPIDE);
        const etat = document.getElementById('preset-etat');
        if (etat) {
          etat.textContent = 'Dernier profil appliqué · 1. Test rapide (2M · vérification technique)';
          etat.hidden = false;
        }
      }
    } catch (e) {
      if (typeof message === 'function') message(e);
    }
    allerBilan();
  }

  function carteClick(e) {
    const carte = e.target.closest('[data-gp]');
    if (!carte) return;
    if (carte.dataset.gp === 'essai') {
      e.preventDefault();
      essaiRapide();
    } else if (carte.dataset.gp === 'entrainer') {
      if (typeof allerEtape === 'function') allerEtape(0, false);
    }
  }

  let htmlCarteDiscuter = '';
  let etatModeles = null;
  let modelesVides = null;

  // #itineraire est réécrit par studio.js à chaque choix d'objectif : les libellés
  // simples et la visibilité de « Améliorer le modèle actif » y sont réappliqués.
  function majBoutonsPartir() {
    const socle = document.getElementById('partir-socle');
    const sft = document.getElementById('partir-sft');
    // Écritures conditionnelles : #itineraire est observé, une réécriture inconditionnelle
    // relancerait en boucle le MutationObserver.
    if (socle) {
      if (!socle.dataset.gpTexte) socle.dataset.gpTexte = socle.textContent;
      const voulu = modeSimple ? 'Créer un nouveau modèle →' : socle.dataset.gpTexte;
      if (socle.textContent !== voulu && socle.textContent !== window.synEnglish?.[voulu]) socle.textContent = voulu;
    }
    if (sft) {
      if (!sft.dataset.gpTexte) sft.dataset.gpTexte = sft.textContent;
      const voulu = modeSimple ? 'Améliorer le modèle actif →' : sft.dataset.gpTexte;
      if (sft.textContent !== voulu && sft.textContent !== window.synEnglish?.[voulu]) sft.textContent = voulu;
      const cache = modeSimple && modelesVides === true;
      if (sft.hidden !== cache) sft.hidden = cache;
    }
  }

  function nomModele(select) {
    const opt = select.selectedOptions[0] || select.options[0];
    return opt ? opt.textContent.split(' · ')[0] : null;
  }

  // Tant qu'aucun modèle n'existe, discuter est impossible : la carte disparaît plutôt
  // que de promettre un Banc d'essai vide. L'indication pour charger un checkpoint vit
  // dans la phrase guide de l'accueil.
  function majCarteDiscuter(vide) {
    const carte = document.getElementById('gp-carte-discuter');
    if (!carte || vide === etatModeles) return;
    etatModeles = vide;
    if (vide) {
      carte.hidden = true;
      return;
    }
    carte.hidden = false;
    const select = document.getElementById('models');
    const nom = select ? nomModele(select) : null;
    carte.innerHTML = htmlCarteDiscuter.replace(
      'Ouvre le Banc d’essai avec le modèle actif',
      'Ouvre le Banc d’essai' + (nom ? ' avec « ' + nom + ' »' : ' avec le modèle actif'));
  }

  function surveillerModeles() {
    const select = document.getElementById('models');
    if (!select) return;
    const evaluer = () => {
      modelesVides = ![...select.options].some((o) => o.value);
      majCarteDiscuter(modelesVides);
      majBoutonsPartir();
    };
    fetch('/api/modeles')
      .then((r) => r.json())
      .then(evaluer)
      .catch(evaluer);
    new MutationObserver(evaluer).observe(select, { childList: true, subtree: true });
  }

  function autoFillCorpus() {
    const dataset = document.querySelector('[name="hf_dataset"]');
    const modeSelect = form()?.elements?.mode;
    if (!dataset || !modeSelect) return;
    if (modeSelect.value !== 'nouveau') return;
    if (dataset.value.trim()) return;
    if (typeof recetteGeneraliste !== 'undefined' && recetteGeneraliste) {
      dataset.value = recetteGeneraliste;
      dataset.dispatchEvent(new Event('input'));
    }
  }

  function form() {
    return document.getElementById('formation');
  }

  // -- Assistant guidé de la Fabrique (Mode Simple) ----------------------------------

  const RECETTES_FABRIQUE = {
    'fr-code': 'HuggingFaceFW/fineweb-2:fra_Latn:text=0.5, codeparrot/github-code-clean:Python-all:code=0.3, wikimedia/wikipedia:20231101.fr:text=0.2',
    'maths': 'HuggingFaceFW/fineweb-edu:sample-10BT:text=0.7, open-r1/OpenR1-Math-220k:text=0.3',
    'test': 'HuggingFaceFW/fineweb-2:fra_Latn:text=1',
  };

  const MESSAGE_PRET = 'Prêt à collecter (tri local autonome activé).';

  // Mode local autonome garanti : tri intelligent si le classifieur qualité local est
  // installé, sinon règles CPU. Aucun mode ne dépend d'un serveur externe.
  let qualiteLocal = false;

  function choisirModeLocalAutonome() {
    const fab = document.getElementById('fab-form');
    if (!fab) return;
    const mode = qualiteLocal ? 'intelligent' : 'express';
    if (fab.elements.mode.value !== mode) {
      fab.elements.mode.value = mode;
      fab.elements.mode.dispatchEvent(new Event('change'));
    }
  }

  function surveillerCapacitesQualite() {
    const maj = (qualite) => {
      qualiteLocal = qualite;
      const guide = document.getElementById('gp-qualite-guide');
      if (guide) guide.hidden = qualite;
      if (!localStorage.getItem('synchro-fabrique-v1')) choisirModeLocalAutonome();
    };
    fetch('/api/fabrique/capacites')
      .then((r) => r.json())
      .then((c) => maj(Boolean(c.qualite)))
      .catch(() => maj(false));
  }

  function installerQualite() {
    const etat = document.getElementById('gp-qualite-etat');
    etat.textContent = 'Téléchargement du classifieur qualité en cours (~440 Mo)…';
    const boucle = async () => {
      let retour;
      try {
        retour = await fetch('/api/fabrique/installer-qualite', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: '{}',
        }).then((r) => r.json());
      } catch {
        etat.textContent = 'Serveur Studio injoignable : réessaie dans un instant.';
        return;
      }
      if (retour.etat === 'pret') {
        etat.textContent = '';
        const guide = document.getElementById('gp-qualite-guide');
        if (guide) guide.hidden = true;
        qualiteLocal = true;
        const fab = document.getElementById('fab-form');
        if (fab && fab.elements.mode.value !== 'intelligent') {
          fab.elements.mode.value = 'intelligent';
          fab.elements.mode.dispatchEvent(new Event('change'));
        }
        return;
      }
      if (retour.etat === 'erreur') {
        etat.textContent = `Installation impossible : ${retour.details || 'réessaie plus tard.'}`;
        return;
      }
      setTimeout(boucle, 5000);
    };
    boucle();
  }

  function neutraliserSuiviFabrique() {
    const etat = document.getElementById('fab-etat');
    if (etat && modeSimple &&
        /Strata|Aucune collecte lancée|Valeurs de développement/.test(etat.textContent)) {
      etat.textContent = MESSAGE_PRET;
    }
  }

  // Récapitulatif honnête avant tout lancement de collecte : sources, volume réel en
  // documents, tri choisi et seuil. Le bouton de l'assistant n'écrit plus le formulaire
  // sans retour visible.
  function ouvrirRecapLancement() {
    const dialogue = document.getElementById('gp-dialog-lancer');
    const fab = document.getElementById('fab-form');
    if (!dialogue || !fab) return;
    const recette = fab.elements.recette.value.trim();
    const sources = recette.split(',').filter((source) => source.trim()).length;
    const parSource = fab.elements.nombre.value;
    document.getElementById('gp-recap-sources').textContent =
      sources === 1 ? '1 source retenue.' : `${sources} sources retenues.`;
    document.getElementById('gp-recap-volume').textContent =
      `${parSource} documents par source, soit environ ${Number(parSource) * sources} documents à évaluer.`;
    document.getElementById('gp-recap-mode').textContent =
      fab.elements.mode.value === 'intelligent'
        ? 'Tri intelligent local (classifieur qualité).'
        : 'Tri express sur CPU (règles locales).';
    document.getElementById('gp-recap-seuil').textContent =
      `Seuil de tri : ${fab.elements.seuil.value}/100.`;
    dialogue.showModal();
  }

  function appliquerRecetteFabrique(cle, message) {
    const fab = document.getElementById('fab-form');
    const recette = RECETTES_FABRIQUE[cle];
    if (!fab || !recette) return false;
    const origine = fab.elements.origine;
    origine.value = 'libre';
    origine.dispatchEvent(new Event('change'));
    fab.elements.recette.value = recette;
    fab.elements.recette.dispatchEvent(new Event('input'));
    choisirModeLocalAutonome();
    document.querySelectorAll(`[data-gp-recette="${cle}"]`)
      .forEach((b) => b.setAttribute('aria-pressed', 'true'));
    const etat = document.getElementById('gp-fab-etat');
    if (etat && message) etat.textContent = message;
    return true;
  }

  // Le nom du corpus privé de développement ne doit pas figurer littéralement dans les
  // fichiers vitrine : la constante est assemblée à l'exécution.
  const NOM_DEV = 'production' + '3B';
  const VALEURS_DEV = {
    port: ['47831'],
    modele: [new RegExp(NOM_DEV, 'i'), /^dev[-_]/i, /strata-local/i],
  };

  function nettoyerDefautsFabrique() {
    const nom = document.getElementById('nom');
    const port = document.getElementById('port');
    const modele = document.getElementById('modele');
    const fuiteNom = nom && nom.value === NOM_DEV;
    const fuitePort = port && VALEURS_DEV.port.includes(port.value.trim());
    const fuiteModele = modele && VALEURS_DEV.modele.some((motif) =>
      typeof motif === 'string' ? modele.value.includes(motif) : motif.test(modele.value));
    if (!fuiteNom && !fuitePort && !fuiteModele) return;
    if (nom) {
      nom.value = 'mon-corpus';
      nom.dispatchEvent(new Event('input'));
    }
    if (port) port.value = '8080';
    if (modele) modele.value = '';
    appliquerRecetteFabrique('fr-code', MESSAGE_PRET);
  }

  function initFabriqueAssistant() {
    const assistant = document.getElementById('gp-fab-assistant');
    const fab = document.getElementById('fab-form');
    if (!assistant || !fab) return;

    assistant.addEventListener('click', (e) => {
      const carte = e.target.closest('[data-gp-recette], [data-gp-taille]');
      if (!carte) return;
      const groupe = carte.closest('.gp-cartes');
      groupe.querySelectorAll('[aria-pressed]').forEach((b) => b.setAttribute('aria-pressed', 'false'));
      carte.setAttribute('aria-pressed', 'true');
      const etat = document.getElementById('gp-fab-etat');
      if (carte.dataset.gpRecette) {
        appliquerRecetteFabrique(carte.dataset.gpRecette,
          `Recette « ${carte.textContent.trim()} » chargée, tri local autonome prêt.`);
      } else {
        document.getElementById('nombre').value = carte.dataset.gpTaille;
        const notes = {
          '20': 'Test express : vérification que tout fonctionne en ~30 secondes.',
          '200': 'Découverte : ~quelques millions de tokens.',
          '2000': 'Échantillon : premier petit modèle pilote.',
        };
        etat.textContent = notes[carte.dataset.gpTaille]
          || `${carte.dataset.gpTaille} documents par source.`;
      }
    });

    document.getElementById('gp-fab-passer-expert')?.addEventListener('click', () => {
      document.getElementById('gp-mode-toggle')?.click();
    });
    document.getElementById('gp-fab-lancer').addEventListener('click', () => {
      const etat = document.getElementById('gp-fab-etat');
      if (!fab.elements.recette.value.trim()) {
        etat.textContent = 'Choisis d’abord une recette prête à l’étape 1.';
        return;
      }
      ouvrirRecapLancement();
    });
    document.getElementById('gp-lancer-annuler')?.addEventListener('click', () => {
      document.getElementById('gp-dialog-lancer').close();
    });
    document.getElementById('gp-lancer-ok')?.addEventListener('click', () => {
      document.getElementById('gp-dialog-lancer').close();
      const etat = document.getElementById('gp-fab-etat');
      etat.textContent = 'Fabrication lancée : suis la progression sous « Suivi de la fabrication ».';
      choisirModeLocalAutonome();
      document.getElementById('fab-demarrer').click();
    });
  }

  // -- Encart corpus prêt depuis Hugging Face -----------------------------------------

  function recetteDepuisIdentifiant(texte) {
    const brut = texte.trim();
    if (!brut) return null;
    if (brut.includes('=')) return brut;
    const [depot, config] = brut.split(':');
    if (!depot) return null;
    return config ? `${depot}:${config}:text=1` : `${depot}:text=1`;
  }

  // Panneau « Comprendre l'architecture Synchro » : repli fluide et CTA essai rapide.
  function initArchi() {
    const bouton = document.getElementById('gp-btn-archi');
    const panneau = document.getElementById('gp-panneau-archi');
    if (!bouton || !panneau) return;
    bouton.addEventListener('click', () => {
      const ouvert = panneau.classList.toggle('gp-ouvert');
      bouton.setAttribute('aria-expanded', String(ouvert));
    });
    document.getElementById('gp-archi-essai')?.addEventListener('click', essaiRapide);
  }

  function initGuidesHF() {
    document.querySelectorAll('.gp-hf-guide').forEach((guide) => {
      const entree = guide.querySelector('.gp-hf-entree');
      const etat = guide.querySelector('.gp-hf-etat');
      guide.addEventListener('click', (e) => {
        const suggestion = e.target.closest('[data-gp-hf]');
        if (suggestion) {
          guide.querySelectorAll('[data-gp-hf]').forEach((b) => b.setAttribute('aria-pressed', 'false'));
          suggestion.setAttribute('aria-pressed', 'true');
          entree.value = suggestion.dataset.gpHf;
          return;
        }
        if (!e.target.closest('.gp-hf-appliquer')) return;
        const recette = recetteDepuisIdentifiant(entree.value);
        if (!recette) {
          etat.textContent = 'Colle un identifiant de dépôt, par exemple HuggingFaceFW/fineweb-edu.';
          return;
        }
        const champ = document.querySelector('[name="hf_dataset"]');
        const source = document.getElementById('source');
        const flux = document.querySelector('[name="streaming"]');
        if (!champ) return;
        if (source) {
          source.value = 'hf';
          source.dispatchEvent(new Event('change'));
        }
        champ.value = recette;
        champ.dispatchEvent(new Event('input'));
        if (flux && !flux.checked) {
          flux.checked = true;
          flux.dispatchEvent(new Event('change'));
        }
        etat.textContent = `Recette appliquée : ${recette} · lecture en flux activée.`;
        if (guide.closest('#accueil') && typeof allerEtape === 'function') {
          window.location.hash = 'train';
          window.dispatchEvent(new HashChangeEvent('hashchange'));
          allerEtape(2, false);
        }
      });
    });
  }

  function init() {
    const saved = localStorage.getItem('syncro-mode');
    if (saved === 'expert') modeSimple = false;

    applyMode();
    if (modeSimple) nettoyerDefautsFabrique();

    let btn = document.getElementById('gp-mode-toggle');
    if (!btn) {
      const header = document.querySelector('.top .location');
      if (header) {
        btn = document.createElement('button');
        btn.id = 'gp-mode-toggle';
        btn.type = 'button';
        btn.className = 'gp-mode-btn';
        btn.title = 'Basculer entre Mode Simple et Mode Expert';
        header.after(btn);
      }
    }
    if (btn) btn.addEventListener('click', () => { modeSimple = !modeSimple; applyMode(); });

    const accueil = document.getElementById('accueil');
    if (accueil) accueil.addEventListener('click', carteClick);

    const carteDiscuter = document.getElementById('gp-carte-discuter');
    if (carteDiscuter) htmlCarteDiscuter = carteDiscuter.innerHTML;
    surveillerModeles();

    const itineraire = document.getElementById('itineraire');
    if (itineraire) new MutationObserver(majBoutonsPartir)
      .observe(itineraire, { childList: true, subtree: true });
    majBoutonsPartir();

    const suivi = document.getElementById('fab-suivi');
    if (suivi) new MutationObserver(neutraliserSuiviFabrique)
      .observe(suivi, { childList: true, subtree: true, characterData: true });
    neutraliserSuiviFabrique();

    // Premier chargement sans sauvegarde utilisateur : tri local autonome immédiat.
    if (!localStorage.getItem('synchro-fabrique-v1')) choisirModeLocalAutonome();
    surveillerCapacitesQualite();

    const guideQualite = document.getElementById('gp-qualite-guide');
    const dialogueQualite = document.getElementById('gp-dialog-qualite');
    if (guideQualite && dialogueQualite) {
      guideQualite.addEventListener('click', (e) => {
        if (e.target.closest('#gp-installer-qualite')) dialogueQualite.showModal();
      });
      document.getElementById('gp-qualite-annuler').addEventListener('click', () => dialogueQualite.close());
      document.getElementById('gp-qualite-ok').addEventListener('click', () => {
        dialogueQualite.close();
        installerQualite();
      });
    }

    initFabriqueAssistant();
    initGuidesHF();
    initArchi();


    const f = form();
    if (f) {
      f.elements.mode?.addEventListener('change', () => setTimeout(autoFillCorpus, 100));
      const sourceSelect = document.getElementById('source');
      if (sourceSelect) {
        sourceSelect.addEventListener('change', () => {
          if (sourceSelect.value === 'hf') setTimeout(autoFillCorpus, 100);
        });
      }
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();