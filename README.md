Gruparea site-urilor dupa similaritatea logo-urilor fara ML

Scop
Acest proiect are ca scop extragerea logo-urilor de pe site-uri web si gruparea site-urilor care folosesc logo-uri vizual similare, fara utilizarea algoritmilor clasici de machine learning pentru clustering.


Descrierea solutiei

1. Extragerea logo-urilor
Pentru fiecare domeniu se incearca extragerea logo-ului folosind HTML static, in urmatoarea ordine:
1. og:image
2. imagini <img> cu nume de fisier sugestiv (logo.png etc.)
3. imagini <img> folosind heuristici HTML (alt, class, header, nav)
4. detectarea SVG inline (logata, dar neprocesata)

Procesarea este realizata in paralel.


2. Filtrarea imaginilor non-logo
Multe site-uri expun imagini fotografice in loc de logo-uri reale.

Pentru a evita gruparea gresita:
- sunt eliminate imaginile cu densitate mare de muchii
- sunt eliminate imaginile cu foarte multe culori diferite

Aceasta etapa prioritizeaza precizia in detrimentul recall-ului.


3. Reprezentare vizuala
Fiecare logo valid este reprezentat prin:
- perceptual hash (pHash)
- histograma de culori HSV
- imagine grayscale pentru rafinare

Nu sunt utilizate modele de machine learning.


4. Similaritate si grupare
Similaritatea este calculata in doi pasi:
1. pHash + similaritate de culoare (rapid)
2. SSIM aplicat doar daca scorul initial este mare

Gruparea este realizata folosind o structura Union-Find.


Fisiere generate
- logos/ – logo-uri extrase
- logo_groups.json – grupurile finale
- logo_groups_visualization.html – grupuri alese aleator
- failed_domains.txt – domenii esuate si motivele


Performanta
- Extragerea este limitata de retea
- Clustering-ul ruleaza rapid pentru ~1000–2000 logo-uri
- Timp total: aproximativ 20–25 minute


Limitari
- Logo-urile randate prin JavaScript nu sunt extrase
- SVG inline nu sunt rasterizate
- Unele site-uri nu expun logo-uri clare

