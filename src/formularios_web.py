"""Formularios web para las dos pruebas con personas de la fase 4.

Genera dos páginas autocontenidas (se abren con doble clic o desde GitHub Pages, también en el celular):

  docs/validacion/formulario_nombres.html   30 juegos; la persona elige la tipología que mejor describe cada uno.
  docs/usabilidad/formulario_sus.html       4 tareas con cronómetro y las 10 preguntas del cuestionario SUS.

No envían datos a ningún servidor: al terminar, la persona descarga (o copia) un CSV y lo manda al equipo.
Los CSV se guardan en docs/validacion/respuestas_<alias>.csv y docs/usabilidad/sus_<alias>.csv, y se procesan con

  python -m src.validacion_humana --parte acuerdo
  python -m src.usabilidad

Uso: python -m src.formularios_web
"""
import ast
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITIO = 'https://sjaradev.github.io/steam-videogames-ml/'

BASE = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%(titulo)s</title><style>
:root{font:16px system-ui,sans-serif;color:#17243a;background:#f3f6fa}*{box-sizing:border-box}
body{margin:0 auto;max-width:760px;padding:20px}p,li{line-height:1.55}h1{font-size:1.6rem}h2{font-size:1.15rem;margin:0 0 6px}
label{display:block;margin:10px 0 6px}section{background:#fff;border:1px solid #dce4ee;border-radius:14px;padding:18px;margin:16px 0}
button{background:#164d8a;color:#fff;border:0;border-radius:8px;padding:11px 16px;font:inherit;cursor:pointer;margin:4px 6px 4px 0}
button.sec{background:#edf3fa;color:#164d8a}button:disabled{opacity:.5}
select,input[type=text]{width:100%%;padding:10px;font:inherit;border:1px solid #aebed0;border-radius:8px}
.tag{display:inline-block;background:#edf3fa;padding:3px 8px;margin:2px;border-radius:6px;font-size:.85rem}.nota{color:#425772;font-size:.92rem}
.falta{border-color:#c26a2b;border-width:2px}fieldset{border:0;padding:0;margin:0}legend{font-weight:600;padding:0;margin-bottom:8px}
.escala{display:flex;gap:6px;flex-wrap:wrap;align-items:center}.escala label{margin:0;border:1px solid #aebed0;border-radius:8px;padding:9px 14px;cursor:pointer}
.escala label:has(input:checked){background:#164d8a;color:#fff}textarea{width:100%%;height:110px;font:13px monospace}
:focus-visible{outline:3px solid #a85c00;outline-offset:2px}</style></head><body>
%(cuerpo)s
<section id="fin"><h2>Terminar</h2><p id="estado" role="status" class="nota"></p>
<button id="bajar">Descargar mis respuestas</button><button id="copiar" class="sec">Copiar como texto</button>
<p class="nota">Manda el archivo (o el texto copiado) a quien te pidió responder. Esta página no envía ni guarda nada por su cuenta.</p>
<textarea id="texto" readonly hidden aria-label="Respuestas como texto"></textarea></section>
<script>
const $=id=>document.getElementById(id);
const celda=v=>/[",\\n]/.test(v)?'"'+String(v).replaceAll('"','""')+'"':v;
const alias=()=>($('alias').value.trim().toLowerCase().normalize('NFD').replace(/[^a-z0-9]+/g,'')||'');
%(script)s
function listo(){const f=faltan();document.querySelectorAll('.falta').forEach(e=>e.classList.remove('falta'));
 if(f.length){f[0].classList.add('falta');f[0].scrollIntoView({behavior:'smooth',block:'center'});$('estado').textContent='Faltan '+f.length+' respuestas. Te llevamos a la primera.';return null}
 $('estado').textContent='Listo, gracias.';return csv()}
$('bajar').onclick=()=>{const t=listo();if(!t)return;const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+t],{type:'text/csv'}));a.download='%(prefijo)s_'+alias()+'.csv';a.click()};
$('copiar').onclick=async()=>{const t=listo();if(!t)return;$('texto').hidden=false;$('texto').value=t;$('texto').select();try{await navigator.clipboard.writeText(t);$('estado').textContent='Copiado. Pégalo en un mensaje.'}catch{$('estado').textContent='Copia el texto del recuadro.'}};
</script></body></html>"""

ALIAS = '<section><label for="alias"><b>Tu nombre o un alias</b></label><input type="text" id="alias" maxlength="20" autocomplete="off"><p class="nota">Solo sirve para distinguir los archivos. En el informe no aparece ningún nombre.</p></section>'

NOMBRES = """const JUEGOS=%s,TIPOS=%s;
const cont=$('juegos');
JUEGOS.forEach((j,i)=>{const s=document.createElement('section');s.id='j'+j.item;
 const h=document.createElement('h2');h.textContent=(i+1)+' de '+JUEGOS.length+'. '+j.nombre;
 const p=document.createElement('p');j.tags.forEach(t=>{const e=document.createElement('span');e.className='tag';e.textContent=t;p.append(e)});
 const a=document.createElement('a');a.href='https://store.steampowered.com/app/'+j.appid+'/';a.target='_blank';a.rel='noopener';a.textContent='Ver en Steam';a.className='nota';
 const l=document.createElement('label');l.textContent='¿Qué tipología lo describe mejor?';l.htmlFor='r'+j.item;
 const sel=document.createElement('select');sel.id='r'+j.item;sel.add(new Option('Elige una…',''));
 TIPOS.forEach(t=>sel.add(new Option(t[0]+'. '+t[1],t[0])));sel.add(new Option('0. Ninguna lo describe','0'));
 s.append(h,p,a,l,sel);cont.append(s)});
const faltan=()=>[...(alias()?[]:[$('alias').parentElement]),...JUEGOS.filter(j=>$('r'+j.item).value==='').map(j=>$('j'+j.item))];
const csv=()=>['item,appid,name,respuesta',...JUEGOS.map(j=>[j.item,j.appid,celda(j.nombre),$('r'+j.item).value].join(','))].join('\\n')+'\\n';"""

TAREAS = [
    ('buscar', 'Busca un juego que conozcas y abre su ficha.', 'Quedaste viendo la página de detalle de ese juego.'),
    ('clasificar', 'Imagina que estás haciendo un juego de terror en primera persona. Usa «Clasificar un juego por etiquetas» y averigua en qué tipología queda.', 'Viste el nombre de la tipología asignada.'),
    ('comparar', 'Compara dos juegos entre sí y di qué etiquetas tienen en común.', 'Viste la lista de etiquetas en común.'),
    ('explicar', 'Elige una tipología en «Explorar tipologías» y explica en voz alta, con tus palabras, qué tipo de juegos reúne.', 'Pudiste explicarla sin ayuda.'),
]
SUS = [
    'Creo que me gustaría usar este sistema con frecuencia.', 'Encontré el sistema innecesariamente complejo.',
    'Me pareció que el sistema era fácil de usar.', 'Creo que necesitaría el apoyo de una persona técnica para poder usarlo.',
    'Encontré que las distintas funciones del sistema estaban bien integradas.', 'Me pareció que había demasiada inconsistencia en el sistema.',
    'Imagino que la mayoría de las personas aprendería a usar este sistema muy rápido.', 'Encontré el sistema muy incómodo de usar.',
    'Me sentí con mucha confianza al usar el sistema.', 'Tuve que aprender muchas cosas antes de poder usar el sistema.',
]
USAB = """const TAREAS=%s,SUS=%s;const datos={};
TAREAS.forEach((t,i)=>{const s=document.createElement('section');s.id='t_'+t[0];datos[t[0]]={ms:null,ok:null,ini:null};
 s.innerHTML='<h2>Tarea '+(i+1)+' de '+TAREAS.length+'</h2><p></p><p class="nota"></p><button>Empezar</button><button class="sec" disabled>Lo logré</button><button class="sec" disabled>No pude</button><p class="nota" role="status"></p>';
 const [p,n,e]=s.querySelectorAll('p');p.textContent=t[1];n.textContent='Se considera lograda si: '+t[2];
 const [a,b,c]=s.querySelectorAll('button');
 a.onclick=()=>{datos[t[0]]={ini:Date.now(),ms:null,ok:null};a.disabled=true;b.disabled=c.disabled=false;e.textContent='Cronómetro en marcha. Vuelve aquí cuando termines.'};
 const fin=ok=>{const d=datos[t[0]];d.ms=Date.now()-d.ini;d.ok=ok;b.disabled=c.disabled=true;e.textContent=(ok?'Lograda':'No lograda')+' en '+Math.round(d.ms/1000)+' segundos.'};
 b.onclick=()=>fin(1);c.onclick=()=>fin(0);$('tareas').append(s)});
SUS.forEach((q,i)=>{const s=document.createElement('section');s.id='s'+(i+1);const f=document.createElement('fieldset'),l=document.createElement('legend');l.textContent=(i+1)+'. '+q;
 const d=document.createElement('div');d.className='escala';for(let v=1;v<=5;v++){const b=document.createElement('label'),r=document.createElement('input');r.type='radio';r.name='q'+(i+1);r.value=v;b.append(r,' '+v);d.append(b)}
 f.append(l,d);s.append(f);$('sus').append(s)});
const val=i=>document.querySelector('input[name=q'+i+']:checked')?.value;
const faltan=()=>[...(alias()?[]:[$('alias').parentElement]),...TAREAS.filter(t=>datos[t[0]].ok===null).map(t=>$('t_'+t[0])),...SUS.map((_,i)=>i+1).filter(i=>!val(i)).map(i=>$('s'+i))];
const csv=()=>['campo,valor',...TAREAS.flatMap(t=>[t[0]+'_ok,'+datos[t[0]].ok,t[0]+'_seg,'+(datos[t[0]].ms/1000).toFixed(1)]),...SUS.map((_,i)=>'q'+(i+1)+','+val(i+1))].join('\\n')+'\\n';"""


def js(x):
    return json.dumps(x, ensure_ascii=False).replace('</', '<\\/')


def main():
    d = ROOT / 'docs/validacion'
    f = pd.read_csv(d / 'formulario_validacion.csv', encoding='utf-8-sig')
    t = pd.read_csv(d / 'tipologias_para_evaluadores.csv', encoding='utf-8-sig')
    juegos = [{'item': int(r['item']), 'appid': int(r['appid']), 'nombre': r['name'], 'tags': ast.literal_eval(r['tags'])[:12]} for _, r in f.iterrows()]
    cuerpo = ('<h1>¿Qué tipo de juego es?</h1><section><p>Verás 30 juegos de Steam. Para cada uno, elige en la lista el grupo cuyo nombre '
              'lo describe mejor. Cada grupo se nombra con sus tres etiquetas más características.</p><p>No hay respuestas correctas: nos interesa tu opinión. '
              'Si no conoces el juego, guíate por sus etiquetas o ábrelo en Steam. Si ningún grupo calza, elige «0. Ninguna». Responde sin comentarlo con otras personas. '
              'Toma unos 15 minutos.</p></section>' + ALIAS + '<div id="juegos"></div>')
    (d / 'formulario_nombres.html').write_text(BASE % {'titulo': 'Validación de tipologías · Grupo 11', 'cuerpo': cuerpo, 'prefijo': 'respuestas',
        'script': NOMBRES % (js(juegos), js([[int(a), b] for a, b in t.values]))}, encoding='utf-8')
    u = ROOT / 'docs/usabilidad'
    u.mkdir(parents=True, exist_ok=True)
    cuerpo = (f'<h1>Prueba de uso del explorador de juegos</h1><section><p>Abre el <a href="{SITIO}" target="_blank" rel="noopener">explorador de videojuegos</a> en otra pestaña. '
              'Haz las cuatro tareas en orden y sin ayuda: pulsa «Empezar», hazla en la otra pestaña y vuelve a marcar si la lograste. Al final hay diez preguntas cortas.</p>'
              '<p>Evaluamos la página, no a ti. Toma unos 15 minutos.</p></section>' + ALIAS +
              '<div id="tareas"></div><section><h2>Tu opinión</h2><p>Marca de 1 (muy en desacuerdo) a 5 (muy de acuerdo).</p></section><div id="sus"></div>')
    (u / 'formulario_sus.html').write_text(BASE % {'titulo': 'Prueba de usabilidad · Grupo 11', 'cuerpo': cuerpo, 'prefijo': 'sus',
                                                    'script': USAB % (js(TAREAS), js(SUS))}, encoding='utf-8')
    print('Formularios generados en docs/validacion y docs/usabilidad.')


if __name__ == '__main__':
    main()
