JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="why-hjorth-clip-plot">
      <rect x="826" y="562" width="642" height="268"/>
    </clipPath>
    <clipPath id="why-hjorth-clip-fresh">
      <rect id="why-hjorth-clip-fresh-rect" x="826" y="560" width="232" height="272"/>
    </clipPath>
    <clipPath id="why-hjorth-clip-prev">
      <rect id="why-hjorth-clip-prev-rect" x="1074" y="560" width="394" height="272"/>
    </clipPath>
    <clipPath id="why-hjorth-clip-eye">
      <path d="M229 435 C235 428 248 428 258 434 C250 441 236 442 229 435 Z"/>
    </clipPath>
  </defs>

  <g id="why-hjorth-room">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>

    <g id="why-hjorth-window">
      <rect x="0" y="274" width="76" height="378" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <rect x="0" y="286" width="60" height="352" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="0" y1="322" x2="60" y2="322" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="358" x2="60" y2="358" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="394" x2="60" y2="394" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="430" x2="60" y2="430" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="466" x2="60" y2="466" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="502" x2="60" y2="502" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="538" x2="60" y2="538" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="574" x2="60" y2="574" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="0" y1="610" x2="60" y2="610" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect x="0" y="646" width="88" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <g id="why-hjorth-acoustic-panels">
      <rect x="116" y="406" width="70" height="186" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="134" y1="424" x2="134" y2="574" stroke="var(--sk-pale-strong)" stroke-width="3"/>
      <line x1="151" y1="424" x2="151" y2="574" stroke="var(--sk-pale-strong)" stroke-width="3"/>
      <line x1="168" y1="424" x2="168" y2="574" stroke="var(--sk-pale-strong)" stroke-width="3"/>
      <rect x="524" y="406" width="76" height="110" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="618" y="406" width="76" height="110" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <line x1="0" y1="668" x2="1920" y2="668" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="0" y="670" width="1920" height="180" fill="var(--sk-pale)" opacity="0.55"/>
    <line x1="0" y1="848" x2="1920" y2="848" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="0" y="849" width="1920" height="15" fill="var(--sk-pale-strong)"/>

    <ellipse cx="335" cy="852" rx="190" ry="6" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="649" cy="852" rx="74" ry="5" fill="var(--sk-pale-border)" opacity="0.55"/>
    <rect x="812" y="844" width="1084" height="8" rx="4" fill="var(--sk-pale-border)" opacity="0.5"/>
  </g>

  <g id="why-hjorth-headbox-stand">
    <rect x="640" y="732" width="18" height="122" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="633" y="782" width="32" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="674" cy="790" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="665" y1="790" x2="670" y2="790" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M598 852 L614 840 H684 L700 852 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M622 738 H676 V750 C676 756 670 760 662 760 H636 C628 760 622 756 622 750 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="634" cy="748" r="3" fill="var(--sk-card)"/>
    <circle cx="664" cy="748" r="3" fill="var(--sk-card)"/>
  </g>

  <g id="why-hjorth-chair">
    <path d="M402 528 L442 520 L488 830 L446 842 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M398 544 C410 536 426 534 434 544 L478 824 L430 834 C410 738 400 632 398 544 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M412 560 C422 650 434 736 446 818" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M408 696 C420 692 436 690 448 696" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <rect x="404" y="458" width="9" height="82" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="421" y="460" width="9" height="78" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="396" y="514" width="42" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="446" cy="522" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <path d="M392 406 C394 388 418 386 436 394 C454 402 458 430 454 460 C450 482 432 490 412 486 C396 482 390 470 390 454 C390 436 390 422 392 406 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M408 398 C422 414 424 452 414 480" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M392 406 C400 400 406 402 406 418 C406 440 404 458 400 476 C394 472 390 464 390 454 Z" fill="var(--sk-pale)"/>

    <path d="M222 818 H444 C452 818 456 826 456 836 V848 H216 V832 C216 824 218 818 222 818 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="228" y1="832" x2="444" y2="832" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="426" cy="836" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

    <rect x="256" y="794" width="22" height="54" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="250" y="786" width="34" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="267" cy="818" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M138 776 C138 768 148 764 162 764 H356 C370 764 378 770 378 778 C378 788 370 794 358 794 H158 C146 794 138 786 138 776 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="154" y1="774" x2="362" y2="774" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <g id="why-hjorth-person-body">
    <path d="M276 566 C252 578 232 606 218 650 C206 690 202 742 200 848 H434 C432 760 422 664 402 604 C394 582 378 570 356 564 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M356 564 C378 570 394 582 402 604 C422 664 432 760 434 848 H372 C368 746 364 646 352 572 Z" fill="var(--sk-pale-strong)"/>
    <path d="M272 566 C288 594 334 598 358 564" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M266 576 C286 608 338 612 364 574" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="286" y1="598" x2="278" y2="668" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M308 612 C348 616 376 646 382 698" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <path d="M226 708 C242 706 266 710 282 718" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="282" cy="616" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="279" cy="648" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <g id="why-hjorth-arm-hand">
      <path d="M358 656 C380 680 386 732 362 764 C338 784 268 784 214 780 L214 740 C268 740 310 738 320 718 C326 702 324 676 318 660" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M222 738 L224 780" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M232 738 L234 780" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <path d="M332 732 C314 746 286 752 248 752" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M214 744 C194 742 172 746 158 758 C150 765 150 778 158 782 C164 786 174 784 182 780 C186 782 198 782 214 776 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M168 756 C164 762 164 770 170 776" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M180 754 C178 762 178 770 184 774" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M196 758 C192 752 184 750 176 752" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
  </g>

  <g id="why-hjorth-head">
    <path d="M294 514 V572 C316 588 342 586 364 568 L368 494 L306 502 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M326 520 C338 536 346 554 344 574" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <path d="M234 392 C230 406 230 420 227 430 C216 446 210 458 212 467 C214 473 222 476 229 477 C228 483 227 487 225 490 C231 493 235 495 229 498 C227 503 228 507 234 510 C231 519 235 529 248 531 C270 533 296 530 314 518 C346 508 378 490 388 468 C400 442 406 410 400 380 C392 346 362 326 322 324 C276 322 242 350 234 392 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4.5"/>

    <path d="M225 466 C230 468 234 467 236 464" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M230 498 C237 498 244 497 248 495" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M226 416 C238 411 252 411 262 415" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>

    <g id="why-hjorth-eye">
      <path d="M229 435 C235 428 248 428 258 434 C250 441 236 442 229 435 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <g clip-path="url(#why-hjorth-clip-eye)">
        <circle cx="235" cy="435" r="5" fill="var(--sk-navy)"/>
        <circle cx="233.5" cy="433.5" r="1.5" fill="var(--sk-card)"/>
        <rect id="why-hjorth-eyelid" x="225" y="410" width="38" height="20" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <path id="why-hjorth-lash" d="M228 434 C235 427 249 427 259 434" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <path d="M356 462 C368 468 380 470 390 466 C390 486 380 508 366 520 C362 504 358 486 356 462 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M294 432 L292 456 C296 460 306 458 310 450 L312 434 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <g id="why-hjorth-ear">
      <path d="M320 444 C326 434 342 436 346 450 C349 462 344 480 334 482 C324 484 318 474 318 464" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M327 448 C334 445 339 452 338 462 C337 470 332 474 328 472" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <path d="M321 456 C326 458 327 464 322 466" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <g id="why-hjorth-eeg-cap">
      <path d="M234 392 C244 408 268 424 294 432 C312 432 316 424 334 424 C354 424 362 438 362 458 C362 470 374 476 386 472 C402 450 408 418 402 384 C394 348 364 324 322 322 C276 320 242 350 234 392 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M234 392 C244 408 268 424 294 432 C312 432 316 424 334 424 C354 424 362 438 362 458 C362 470 374 476 386 472 L386 462 C376 466 370 462 370 452 C370 430 358 414 334 414 C314 414 308 422 292 422 C270 414 250 400 240 385 Z" fill="var(--sk-pale)"/>

      <path d="M250 362 C292 332 346 330 390 358" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="6 5"/>
      <path d="M240 386 C288 358 348 356 398 386" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="6 5"/>
      <path d="M258 406 C300 386 350 384 396 418" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="6 5"/>
      <path d="M286 330 C276 364 276 398 286 428" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <path d="M322 324 C324 358 326 390 326 422" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <path d="M358 334 C362 368 364 402 364 438" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

      <g id="why-hjorth-chinstrap">
        <path d="M294 428 L272 528" fill="none" stroke="var(--sk-blue-band)" stroke-width="9"/>
        <path d="M294 428 L272 528" fill="none" stroke="var(--sk-navy)" stroke-width="2" stroke-dasharray="1 0"/>
        <path d="M356 462 L286 520" fill="none" stroke="var(--sk-blue-band)" stroke-width="7"/>
        <rect x="275" y="492" width="16" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="295" cy="431" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <path d="M266 524 C266 530 278 534 288 528" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
      </g>

      <g id="why-hjorth-electrodes">
        <circle cx="258" cy="354" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/><circle cx="258" cy="354" r="3.4" fill="var(--sk-blue-line)"/>
        <circle cx="288" cy="338" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/><circle cx="288" cy="338" r="3.4" fill="var(--sk-blue-line)"/>
        <circle cx="322" cy="332" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/><circle cx="322" cy="332" r="3.4" fill="var(--sk-blue-line)"/>
        <circle cx="354" cy="339" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/><circle cx="354" cy="339" r="3.4" fill="var(--sk-blue-line)"/>
        <circle cx="380" cy="356" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/><circle cx="380" cy="356" r="3.4" fill="var(--sk-blue-line)"/>

        <circle cx="246" cy="380" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="246" cy="380" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="278" cy="366" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="278" cy="366" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="314" cy="358" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="314" cy="358" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="348" cy="364" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="348" cy="364" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="382" cy="380" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="382" cy="380" r="3.8" fill="var(--sk-blue-mid)"/>

        <circle cx="264" cy="400" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="264" cy="400" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="296" cy="390" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="296" cy="390" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="330" cy="386" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="330" cy="386" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="362" cy="392" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="362" cy="392" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="388" cy="412" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="388" cy="412" r="3.8" fill="var(--sk-blue-mid)"/>

        <circle cx="284" cy="416" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="284" cy="416" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="314" cy="412" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="314" cy="412" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="362" cy="420" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="362" cy="420" r="3.8" fill="var(--sk-blue-mid)"/>
        <circle cx="384" cy="444" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="384" cy="444" r="3.8" fill="var(--sk-blue-mid)"/>
      </g>
    </g>
  </g>

  <g id="why-hjorth-wire-bundle">
    <path d="M262 354 C312 340 368 346 400 388 C430 426 468 468 518 486" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <path d="M292 338 C340 330 378 348 404 390 C432 430 470 470 518 487" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <path d="M326 332 C364 334 390 356 408 394 C434 434 472 472 518 488" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.2"/>
    <path d="M358 339 C386 346 404 368 416 400 C438 438 474 474 518 489" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M384 356 C404 368 414 388 430 416 C452 450 480 476 518 490" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

    <path d="M252 380 C306 364 364 366 406 402 C436 436 472 474 518 491" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <path d="M284 366 C336 356 378 370 410 406 C438 440 474 476 518 492" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M320 358 C362 358 392 378 414 410 C442 444 476 478 518 493" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.2"/>
    <path d="M354 364 C384 372 406 392 424 418 C450 450 478 480 518 494" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M388 380 C410 392 424 414 440 434 C464 462 486 482 518 495" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

    <path d="M270 400 C320 388 372 392 414 422 C446 452 480 482 518 496" fill="none" stroke="var(--sk-blue-band)" stroke-width="2"/>
    <path d="M302 390 C346 384 384 396 420 426 C450 456 482 484 518 497" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <path d="M336 386 C372 388 400 406 428 432 C456 460 484 486 518 498" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M368 392 C394 402 414 420 436 440 C462 466 488 488 518 499" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M394 412 C414 424 432 440 448 456 C470 476 492 490 518 500" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

    <path d="M290 416 C336 410 382 418 422 442 C454 466 484 488 518 501" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <path d="M320 412 C360 412 396 424 428 446 C458 470 486 490 518 502" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.2"/>
    <path d="M368 420 C398 428 420 444 440 460 C466 480 490 492 518 503" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M390 444 C418 454 436 468 454 478 C476 490 494 496 518 504" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

    <path d="M460 456 L474 476" stroke="var(--sk-navy)" stroke-width="5"/>
    <path d="M488 472 L498 496" stroke="var(--sk-navy)" stroke-width="5"/>

    <path d="M518 484 C554 494 584 504 606 544" fill="none" stroke="var(--sk-navy)" stroke-width="20"/>
    <path d="M518 484 C554 494 584 504 606 544" fill="none" stroke="var(--sk-blue-band)" stroke-width="12"/>
    <path d="M518 484 C554 494 584 504 606 544" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="5 9"/>

    <rect x="512" y="476" width="16" height="32" rx="4" transform="rotate(14 520 492)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="594" y1="538" x2="618" y2="538" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M590 546 C590 538 602 534 622 534 H646 C666 534 676 540 680 552 H584 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-hjorth-trunk-cable">
    <path d="M734 690 C756 690 758 708 776 708 C788 708 792 700 802 700" fill="none" stroke="var(--sk-navy)" stroke-width="16"/>
    <path d="M734 690 C756 690 758 708 776 708 C788 708 792 700 802 700" fill="none" stroke="var(--sk-blue-deep)" stroke-width="9"/>
    <path id="why-hjorth-trunk-pulse" d="M734 690 C756 690 758 708 776 708 C788 708 792 700 802 700" fill="none" stroke="var(--sk-pale)" stroke-width="3.5" stroke-dasharray="10 20"/>
    <rect x="730" y="678" width="16" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="786" y="688" width="16" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-hjorth-headbox">
    <rect x="564" y="552" width="170" height="186" rx="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="566" y="554" width="166" height="22" rx="10" fill="var(--sk-pale-strong)"/>
    <line x1="566" y1="576" x2="732" y2="576" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="580" y="586" width="138" height="92" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <g id="why-hjorth-sockets">
      <circle cx="598" cy="601" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="598" cy="601" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="623" cy="601" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="623" cy="601" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="649" cy="601" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="649" cy="601" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="675" cy="601" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="675" cy="601" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="700" cy="601" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="700" cy="601" r="2.6" fill="var(--sk-blue-deep)"/>

      <circle cx="598" cy="622" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="598" cy="622" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="623" cy="622" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="623" cy="622" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="649" cy="622" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="649" cy="622" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="675" cy="622" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="675" cy="622" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="700" cy="622" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="700" cy="622" r="2.6" fill="var(--sk-blue-deep)"/>

      <circle cx="598" cy="643" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="598" cy="643" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="623" cy="643" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="623" cy="643" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="649" cy="643" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="649" cy="643" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="675" cy="643" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="675" cy="643" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="700" cy="643" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="700" cy="643" r="2.6" fill="var(--sk-blue-deep)"/>

      <circle cx="611" cy="664" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="611" cy="664" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="636" cy="664" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="636" cy="664" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="662" cy="664" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="662" cy="664" r="2.6" fill="var(--sk-blue-deep)"/>
      <circle cx="687" cy="664" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/><circle cx="687" cy="664" r="2.6" fill="var(--sk-blue-deep)"/>
    </g>

    <rect x="584" y="694" width="60" height="28" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="594" y1="702" x2="634" y2="702" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="594" y1="712" x2="634" y2="712" stroke="var(--sk-pale-border)" stroke-width="3"/>

    <rect x="664" y="694" width="24" height="26" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="670" y1="707" x2="682" y2="707" stroke="var(--sk-card)" stroke-width="2.5"/>
    <circle cx="705" cy="707" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="why-hjorth-hb-led" cx="705" cy="707" r="3.5" fill="var(--sk-blue-mid)"/>

    <circle cx="576" cy="564" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="722" cy="564" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="576" cy="726" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="722" cy="726" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
  </g>

  <g id="why-hjorth-recorder-chassis">
    <rect x="832" y="844" width="44" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1828" y="844" width="44" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <rect x="800" y="546" width="1104" height="300" rx="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="820" y="558" width="1000" height="276" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>

    <circle cx="810" cy="582.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="810" cy="627.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="810" cy="672.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="810" cy="717.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="810" cy="762.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="810" cy="807.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

    <circle cx="812" cy="558" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="812" cy="834" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1892" cy="558" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1892" cy="834" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <g id="why-hjorth-recorder-controls">
      <rect x="1834" y="576" width="56" height="240" rx="8" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

      <g id="why-hjorth-roller" transform="rotate(0 1862 618)">
        <circle cx="1862" cy="618" r="22" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1862" cy="618" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="1862" y1="600" x2="1862" y2="636" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1844" y1="618" x2="1880" y2="618" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1862" cy="618" r="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <line x1="1844" y1="664" x2="1880" y2="664" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <line x1="1844" y1="678" x2="1880" y2="678" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <line x1="1844" y1="692" x2="1880" y2="692" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <line x1="1844" y1="706" x2="1880" y2="706" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <line x1="1844" y1="720" x2="1880" y2="720" stroke="var(--sk-blue-line)" stroke-width="4"/>

      <circle cx="1862" cy="752" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="why-hjorth-rec-led" cx="1862" cy="752" r="4" fill="var(--sk-blue-mid)"/>
      <rect x="1848" y="772" width="28" height="30" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1855" y1="787" x2="1869" y2="787" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="why-hjorth-traces-viewport">
    <rect x="826" y="562" width="642" height="268" fill="var(--sk-card)"/>

    <g id="why-hjorth-grid">
      <line x1="879.5" y1="562" x2="879.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="933" y1="562" x2="933" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="986.5" y1="562" x2="986.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1040" y1="562" x2="1040" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1093.5" y1="562" x2="1093.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1147" y1="562" x2="1147" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1200.5" y1="562" x2="1200.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1254" y1="562" x2="1254" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1307.5" y1="562" x2="1307.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1361" y1="562" x2="1361" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="1414.5" y1="562" x2="1414.5" y2="830" stroke="var(--sk-pale)" stroke-width="2"/>

      <rect x="826" y="650" width="642" height="45" fill="var(--sk-pale)" opacity="0.5"/>

      <line x1="826" y1="605" x2="1468" y2="605" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="826" y1="650" x2="1468" y2="650" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="826" y1="695" x2="1468" y2="695" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="826" y1="740" x2="1468" y2="740" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="826" y1="785" x2="1468" y2="785" stroke="var(--sk-pale-strong)" stroke-width="2"/>

      <line x1="826" y1="582.5" x2="1468" y2="582.5" stroke="var(--sk-pale-border)" stroke-width="1.2" stroke-dasharray="4 6" opacity="0.65"/>
      <line x1="826" y1="627.5" x2="1468" y2="627.5" stroke="var(--sk-pale-border)" stroke-width="1.2" stroke-dasharray="4 6" opacity="0.65"/>
      <line x1="826" y1="672.5" x2="1468" y2="672.5" stroke="var(--sk-pale-border)" stroke-width="1.4" stroke-dasharray="4 6" opacity="0.8"/>
      <line x1="826" y1="717.5" x2="1468" y2="717.5" stroke="var(--sk-pale-border)" stroke-width="1.2" stroke-dasharray="4 6" opacity="0.65"/>
      <line x1="826" y1="762.5" x2="1468" y2="762.5" stroke="var(--sk-pale-border)" stroke-width="1.2" stroke-dasharray="4 6" opacity="0.65"/>
      <line x1="826" y1="807.5" x2="1468" y2="807.5" stroke="var(--sk-pale-border)" stroke-width="1.2" stroke-dasharray="4 6" opacity="0.65"/>
    </g>

    <g id="why-hjorth-step2-overlays" clip-path="url(#why-hjorth-clip-plot)" opacity="0" visibility="hidden">
      <rect id="why-hjorth-window-band" x="982" y="562" width="76" height="268" fill="var(--sk-pale-strong)" opacity="0.72"/>
      <line id="why-hjorth-window-edge" x1="982" y1="562" x2="982" y2="830" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="6 5"/>
      <path id="why-hjorth-spread-path" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.8"/>
      <path id="why-hjorth-slope-path" d="" fill="none" stroke="var(--sk-navy)" stroke-width="3.6"/>
    </g>

    <g id="why-hjorth-traces-prev" clip-path="url(#why-hjorth-clip-prev)">
      <path id="why-hjorth-prev-0" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
      <path id="why-hjorth-prev-1" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
      <path id="why-hjorth-prev-2" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" opacity="0.62"/>
      <path id="why-hjorth-prev-3" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
      <path id="why-hjorth-prev-4" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
      <path id="why-hjorth-prev-5" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
    </g>

    <g id="why-hjorth-traces-fresh" clip-path="url(#why-hjorth-clip-fresh)">
      <path id="why-hjorth-fresh-0" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.4"/>
      <path id="why-hjorth-fresh-1" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.4"/>
      <path id="why-hjorth-fresh-2" d="" fill="none" stroke="var(--sk-navy)" stroke-width="4.2"/>
      <path id="why-hjorth-fresh-3" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.4"/>
      <path id="why-hjorth-fresh-4" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.4"/>
      <path id="why-hjorth-fresh-5" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.4"/>
    </g>

    <rect x="826" y="562" width="642" height="268" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>

    <g id="why-hjorth-cursor" transform="translate(1058 0)">
      <rect x="-6" y="562" width="12" height="268" fill="var(--sk-accent-soft)" opacity="0.72"/>
      <line x1="0" y1="560" x2="0" y2="832" stroke="var(--sk-accent)" stroke-width="3.8"/>
      <polygon points="-10,550 10,550 6,563 -6,563" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <polygon points="-10,842 10,842 6,829 -6,829" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle id="why-hjorth-dot-0" cx="0" cy="582.5" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <circle id="why-hjorth-dot-1" cx="0" cy="627.5" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <circle id="why-hjorth-dot-2" cx="0" cy="672.5" r="7" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.6"/>
      <circle id="why-hjorth-dot-3" cx="0" cy="717.5" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <circle id="why-hjorth-dot-4" cx="0" cy="762.5" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <circle id="why-hjorth-dot-5" cx="0" cy="807.5" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="why-hjorth-feature-bay">
    <line x1="1468" y1="562" x2="1468" y2="830" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1460" y1="582.5" x2="1474" y2="582.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1460" y1="627.5" x2="1474" y2="627.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1460" y1="672.5" x2="1474" y2="672.5" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1460" y1="717.5" x2="1474" y2="717.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1460" y1="762.5" x2="1474" y2="762.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1460" y1="807.5" x2="1474" y2="807.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <circle cx="1468" cy="672.5" r="5.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <path d="M1474 672.5 H1490 M1500 650 C1493 650 1490 654 1490 660 V685 C1490 691 1493 695 1500 695" fill="none" stroke="var(--sk-navy)" stroke-width="3.2"/>

    <path id="why-hjorth-three-cap" d="M1506 645 V638 H1570 V645" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.2"/>

    <g id="why-hjorth-slots">
      <rect id="why-hjorth-slot-0" x="1506" y="652" width="18" height="40" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect id="why-hjorth-slot-1" x="1529" y="652" width="18" height="40" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect id="why-hjorth-slot-2" x="1552" y="652" width="18" height="40" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1575" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1598" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1621" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1644" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1667" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1690" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1713" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1736" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1759" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="1782" y="652" width="18" height="40" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    </g>

    <path d="M1506 700 V708 H1800 V700 M1653 708 V722" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-hjorth-labels">
    <rect x="108" y="248" width="244" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="230" y="289" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>

    <line x1="520" y1="374" x2="520" y2="466" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="520" cy="468" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="420" y="320" width="344" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="592" y="361" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">19 EEG channels</text>

    <rect x="1488" y="724" width="322" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1649" y="765" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">13 inputs each</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-hjorth', (function () {
  'use strict';

  var PLOT_LEFT = 826;
  var PLOT_RIGHT = 1468;
  var PLOT_WIDTH = 642;
  var PLOT_TOP = 562;
  var PLOT_HEIGHT = 268;
  var SWEEP_PERIOD = 8.5;
  var WIPE_GAP = 16;
  var WINDOW_PX = 76;
  var TIME_OFFSET = 3.04;
  var SAMPLES = 108;
  var CH_COUNT = 6;
  var CH_Y = [582.5, 627.5, 672.5, 717.5, 762.5, 807.5];

  var refs = null;
  var currentStep = 1;
  var lastEpoch = -99999;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function easeOutCubic(u) {
    var inv = 1 - clamp(u, 0, 1);
    return 1 - inv * inv * inv;
  }

  function smoothstep(u) {
    var c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  // Six distinct, calm, unscaled physiological-style background waveforms (no spikes/seizure)
  function waveOffset(ch, s) {
    switch (ch) {
      case 0:
        return 11.2 * Math.sin(1.45 * s + 0.30) +
                3.6 * Math.sin(2.90 * s + 1.15) +
                1.8 * Math.cos(0.72 * s + 0.10);
      case 1:
        return (8.4 + 3.2 * Math.sin(0.58 * s + 0.40)) * Math.sin(4.15 * s + 0.90) +
                2.0 * Math.sin(1.32 * s + 0.50);
      case 2:
        return 9.0 * Math.sin(2.55 * s + 0.12) +
               4.5 * Math.sin(5.15 * s + 1.72) +
               2.4 * Math.cos(1.18 * s + 0.55) +
               1.5 * Math.sin(7.80 * s + 2.35);
      case 3:
        return 8.4 * Math.sin(1.92 * s + 2.10) -
               3.5 * Math.sin(3.84 * s + 4.20) +
               2.6 * Math.sin(6.50 * s + 0.65);
      case 4:
        return 12.2 * Math.sin(1.12 * s + 1.40) +
                3.0 * Math.sin(2.28 * s + 0.25) +
                1.8 * Math.cos(3.35 * s + 2.80);
      case 5:
        return 4.5 * Math.sin(8.20 * s + 0.50) +
               2.6 * Math.sin(11.65 * s + 1.90) +
               2.0 * Math.sin(2.10 * s + 3.10);
      default:
        return 0;
    }
  }

  function waveY(ch, absTime) {
    return CH_Y[ch] + waveOffset(ch, absTime);
  }

  function buildChannelPath(ch, epoch) {
    var baseTime = epoch * SWEEP_PERIOD;
    var parts = new Array(SAMPLES + 1);
    for (var i = 0; i <= SAMPLES; i++) {
      var u = i / SAMPLES;
      var x = PLOT_LEFT + u * PLOT_WIDTH;
      var y = waveY(ch, baseTime + u * SWEEP_PERIOD);
      parts[i] = (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1);
    }
    return parts.join('');
  }

  function syncEpochPaths(epoch) {
    if (!refs || epoch === lastEpoch) return;
    lastEpoch = epoch;
    for (var ch = 0; ch < CH_COUNT; ch++) {
      refs.freshPaths[ch].setAttribute('d', buildChannelPath(ch, epoch));
      refs.prevPaths[ch].setAttribute('d', buildChannelPath(ch, epoch - 1));
    }
  }

  function breathLevel(t) {
    var p = (((t % 4.4) + 4.4) % 4.4) / 4.4;
    if (p < 0.42) {
      return 0.5 - 0.5 * Math.cos(Math.PI * (p / 0.42));
    }
    return 0.5 + 0.5 * Math.cos(Math.PI * ((p - 0.42) / 0.58));
  }

  function blinkLevel(t) {
    var p1 = ((t + 1.45) % 4.7 + 4.7) % 4.7;
    var b = 0;
    if (p1 < 0.24) {
      b = p1 < 0.085 ? p1 / 0.085 : Math.max(0, 1 - (p1 - 0.085) / 0.155);
    }
    var p2 = ((t + 1.45) % 14.1 + 14.1) % 14.1;
    if (p2 > 0.34 && p2 < 0.56) {
      var u = p2 - 0.34;
      var b2 = u < 0.08 ? u / 0.08 : Math.max(0, 1 - (u - 0.08) / 0.14);
      if (b2 > b) b = b2;
    }
    return smoothstep(b);
  }

  function buildStep2Geometry(tau, epoch, cursorX) {
    var winL = Math.max(PLOT_LEFT, cursorX - WINDOW_PX);
    var winW = Math.max(0, cursorX - winL);
    var baseTime = epoch * SWEEP_PERIOD;
    var wx = winL + winW * 0.5;
    var spreadSegs = [];
    var slopeSegs = [];
    var eps = 0.015;
    var pxPerSec = PLOT_WIDTH / SWEEP_PERIOD;
    var halfLen = 17;

    for (var ch = 0; ch < CH_COUNT; ch++) {
      // Spread whisker: exact local min-to-max within the sliding window behind cursor
      if (winW >= 16) {
        var minY = 9999;
        var maxY = -9999;
        var nSamples = 16;
        for (var k = 0; k <= nSamples; k++) {
          var sx = winL + (k / nSamples) * winW;
          var st = baseTime + ((sx - PLOT_LEFT) / PLOT_WIDTH) * SWEEP_PERIOD;
          var sy = waveY(ch, st);
          if (sy < minY) minY = sy;
          if (sy > maxY) maxY = sy;
        }
        var wxS = wx.toFixed(1);
        var minS = minY.toFixed(1);
        var maxS = maxY.toFixed(1);
        spreadSegs.push(
          'M' + wxS + ' ' + minS + 'V' + maxS +
          'M' + (wx - 5.5).toFixed(1) + ' ' + minS + 'H' + (wx + 5.5).toFixed(1) +
          'M' + (wx - 5.5).toFixed(1) + ' ' + maxS + 'H' + (wx + 5.5).toFixed(1)
        );
      }

      // Slope tangent tick at live cursor crossing: visual speed of change
      var cy = waveY(ch, tau);
      var dyDx = (waveY(ch, tau + eps) - waveY(ch, tau - eps)) / (2 * eps * pxPerSec);
      var norm = Math.sqrt(1 + dyDx * dyDx);
      var dx = halfLen / norm;
      var dy = (halfLen * dyDx) / norm;
      slopeSegs.push(
        'M' + (cursorX - dx).toFixed(1) + ' ' + (cy - dy).toFixed(1) +
        'L' + (cursorX + dx).toFixed(1) + ' ' + (cy + dy).toFixed(1)
      );
    }

    return {
      winL: winL,
      winW: winW,
      spreadD: spreadSegs.join(''),
      slopeD: slopeSegs.join('')
    };
  }

  function renderFrame(t, stepStart) {
    if (!refs) return;

    var tau = Math.max(0, t) + TIME_OFFSET;
    var epoch = Math.floor(tau / SWEEP_PERIOD);
    var u = (tau - epoch * SWEEP_PERIOD) / SWEEP_PERIOD;
    var cursorX = PLOT_LEFT + u * PLOT_WIDTH;

    syncEpochPaths(epoch);

    // Wipe clipping windows
    refs.clipFresh.setAttribute('width', (cursorX - PLOT_LEFT).toFixed(1));
    var prevStart = Math.min(PLOT_RIGHT, cursorX + WIPE_GAP);
    refs.clipPrev.setAttribute('x', prevStart.toFixed(1));
    refs.clipPrev.setAttribute('width', Math.max(0, PLOT_RIGHT - prevStart).toFixed(1));

    // Synchronized shared orange cursor + 6 intersection dots
    refs.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(2) + ' 0)');
    for (var ch = 0; ch < CH_COUNT; ch++) {
      refs.dots[ch].setAttribute('cy', waveY(ch, tau).toFixed(2));
    }

    // Step 2: trailing time-domain window, local spread whiskers, and slope tangents
    if (currentStep >= 2) {
      var s2 = easeOutCubic((t - stepStart) / 0.65);
      if (s2 > 0.002) {
        var geo = buildStep2Geometry(tau, epoch, cursorX);
        refs.step2Group.setAttribute('visibility', 'visible');
        refs.step2Group.setAttribute('opacity', s2.toFixed(3));
        refs.winBand.setAttribute('x', geo.winL.toFixed(1));
        refs.winBand.setAttribute('width', geo.winW.toFixed(1));
        refs.winEdge.setAttribute('x1', geo.winL.toFixed(1));
        refs.winEdge.setAttribute('x2', geo.winL.toFixed(1));
        refs.spreadPath.setAttribute('d', geo.spreadD);
        refs.slopePath.setAttribute('d', geo.slopeD);
      } else {
        refs.step2Group.setAttribute('visibility', 'hidden');
        refs.step2Group.setAttribute('opacity', '0');
      }
      // Gentle emphasis on the 3 Hjorth slots bracket during step 2 (stays blue)
      var capGlow = 0.5 + 0.5 * Math.sin(t * 2.2);
      refs.threeCap.setAttribute('stroke-width', (3.2 + 1.4 * s2 + 0.6 * s2 * capGlow).toFixed(2));
    } else {
      refs.step2Group.setAttribute('visibility', 'hidden');
      refs.step2Group.setAttribute('opacity', '0');
      refs.threeCap.setAttribute('stroke-width', '3.2');
    }

    // Natural resting breathing (torso/shoulders + gently lagged head & cable micro-sway)
    var bBody = breathLevel(t);
    var bHead = breathLevel(t - 0.28);
    var scaleY = 1 + 0.009 * bBody;
    var bodyTy = -1.6 * bBody;
    refs.body.setAttribute(
      'transform',
      'translate(310 848) scale(1 ' + scaleY.toFixed(4) + ') translate(-310 ' + (-848 + bodyTy).toFixed(2) + ')'
    );
    refs.head.setAttribute(
      'transform',
      'translate(0 ' + (-1.7 * bHead).toFixed(2) + ') rotate(' + (0.48 * bHead).toFixed(3) + ' 328 532)'
    );
    refs.wireBundle.setAttribute(
      'transform',
      'translate(' + (-0.5 * bHead).toFixed(2) + ' ' + (-1.1 * bHead).toFixed(2) + ') rotate(' + (0.38 * bHead).toFixed(3) + ' 520 492)'
    );

    // Calm occasional eye blink (with periodic double blink)
    var blink = blinkLevel(t);
    refs.eyelid.setAttribute('transform', 'translate(0 ' + (14.5 * blink).toFixed(2) + ')');
    refs.lash.setAttribute('transform', 'translate(0 ' + (7.8 * blink).toFixed(2) + ')');

    // Trunk cable live electrical flow pulses (headbox -> recorder)
    var dashOff = -((tau * 48) % 30);
    refs.trunkPulse.setAttribute('stroke-dashoffset', dashOff.toFixed(2));

    // Mechanical chart-feed roller rotating steadily with the sweep
    var rollerDeg = ((tau * 42) % 360 + 360) % 360;
    refs.roller.setAttribute('transform', 'rotate(' + rollerDeg.toFixed(2) + ' 1862 618)');

    // Quiet status LEDs on headbox & recorder
    var hbPulse = 0.48 + 0.52 * (0.5 + 0.5 * Math.sin(t * 2.1));
    var recPulse = 0.65 + 0.35 * (0.5 + 0.5 * Math.sin(t * 1.4 + 0.9));
    refs.hbLed.setAttribute('opacity', hbPulse.toFixed(2));
    refs.recLed.setAttribute('opacity', recPulse.toFixed(2));
  }

  return {
    setup: function (api) {
      var root = api.slide;
      var q = function (id) { return root.querySelector('#' + id); };

      var freshPaths = [];
      var prevPaths = [];
      var dots = [];
      for (var ch = 0; ch < CH_COUNT; ch++) {
        freshPaths.push(q('why-hjorth-fresh-' + ch));
        prevPaths.push(q('why-hjorth-prev-' + ch));
        dots.push(q('why-hjorth-dot-' + ch));
      }

      refs = {
        clipFresh: q('why-hjorth-clip-fresh-rect'),
        clipPrev: q('why-hjorth-clip-prev-rect'),
        freshPaths: freshPaths,
        prevPaths: prevPaths,
        cursor: q('why-hjorth-cursor'),
        dots: dots,
        step2Group: q('why-hjorth-step2-overlays'),
        winBand: q('why-hjorth-window-band'),
        winEdge: q('why-hjorth-window-edge'),
        spreadPath: q('why-hjorth-spread-path'),
        slopePath: q('why-hjorth-slope-path'),
        threeCap: q('why-hjorth-three-cap'),
        body: q('why-hjorth-person-body'),
        head: q('why-hjorth-head'),
        wireBundle: q('why-hjorth-wire-bundle'),
        eyelid: q('why-hjorth-eyelid'),
        lash: q('why-hjorth-lash'),
        trunkPulse: q('why-hjorth-trunk-pulse'),
        roller: q('why-hjorth-roller'),
        hbLed: q('why-hjorth-hb-led'),
        recLed: q('why-hjorth-rec-led')
      };

      currentStep = 1;
      lastEpoch = -99999;
      renderFrame(0, 0);
    },

    step: function (n, api) {
      currentStep = clamp(Math.floor(n || 1), 1, 2);
      var t = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      if (currentStep === 1 && refs) {
        refs.step2Group.setAttribute('visibility', 'hidden');
        refs.step2Group.setAttribute('opacity', '0');
        refs.threeCap.setAttribute('stroke-width', '3.2');
      } else {
        renderFrame(t, t);
      }
    },

    draw: function (api, t) {
      var stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      renderFrame(t, stepStart);
    },

    dispose: function () {
      refs = null;
      lastEpoch = -99999;
    }
  };
}()));

JSON
FILE: layout.json
{
  "p1": { "x": 795, "y": 248, "w": 1017 },
  "p2": { "x": 795, "y": 424, "w": 1017 }
}
