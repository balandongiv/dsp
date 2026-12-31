"""Do headline and words fit on every slide at 1920x1080? python fit_words.py"""
from pathlib import Path
from selenium import webdriver
D = Path(__file__).resolve().parents[1] / "part6_frequency_domain_analysis"
o = webdriver.FirefoxOptions(); o.add_argument("-headless")
d = webdriver.Firefox(options=o)
try:
    d.set_page_load_timeout(40)
    d.set_window_size(1920, 1080); d.get((D / "index.html").as_uri())
    g = d.execute_script("return [innerWidth,innerHeight]"); d.set_window_size(3840 - g[0], 2160 - g[1])
    r = d.execute_script("""const o=[];for(const s of document.querySelectorAll('.scene-slide')){s.style.display='block';s.style.visibility='visible';
      const b=s.querySelector('.scene-words'),h=s.querySelector('.assertion-headline').getBoundingClientRect(),p=s.querySelector('.scene-panel').getBoundingClientRect();
      o.push([s.dataset.slideId,b.scrollHeight-b.clientHeight,Math.round(h.bottom-p.top)]);s.style.display='';s.style.visibility=''}return o""")
    bad = [x for x in r if x[1] > 1 or x[2] > 0]
    for x in bad: print(x[0], "words too tall by", x[1], "px; headline over panel by", x[2], "px")
    print(len(r), "slides measured,", len(bad), "do not fit")
finally:
    d.quit()
