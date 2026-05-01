import wtf from 'wtf_wikipedia'
import i18n from 'wtf-plugin-i18n'
import debug from 'wtf-plugin-debug'

wtf.extend(i18n)
wtf.extend(debug)

wtf.extend((models, templates) => {
    templates.largeinitial = 0
    templates.right = 0
    templates.dhr = ''
    templates.sp = 0
    templates.c = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return ""
        }
        return obj.list[0].toString() + "\n\n"
    }
    templates['xxxx-larger'] = 0
    templates['xxxx-larger block'] = 0
    templates['xxx-larger'] = 0
    templates['xxx-larger block'] = 0
    templates['xx-larger'] = 0
    templates['xx-larger block'] = 0
    templates['x-larger'] = 0
    templates['x-larger block'] = 0
    templates['larger'] = 0
    templates['larger block'] = 0
    templates['x-smaller block'] = 0
    templates['xx-smaller block'] = 0
    templates['x-smaller'] = 0
    templates['xx-smaller'] = 0
    templates['smaller block/s'] = 0
    templates['smaller block/e'] = 0
    templates['smaller block'] = 0
    templates['smaller'] = 0
    templates['smallcaps'] = 0
    templates['nm'] = 0
    templates['nw'] = 0
    templates['bc'] = 0
    templates['hi'] = 0
    templates['block center'] = 0
    templates['block center/s'] = ''
    templates['block center/e'] = ''
    templates['block left/s'] = 0
    templates['block left/e'] = 0
    templates['block left'] = 0
    templates['block right'] = 0
    templates['block right/s'] = 0
    templates['block right/e'] = 0
    templates['italic block'] = ''
    templates['italic block/s'] = ''
    templates['italic block/e'] = ''
    templates['narrow'] = 0
    templates['right'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return "\n\n" + obj.list[0].toString()
    }
    templates['float left'] = 0
    templates['float right'] = 0
    templates['float'] = 0
    templates['nop'] = ''
    templates['bar'] = ''
    templates['reflist'] = ''
    templates['rule'] = ''
    templates['footnote'] = ''
    templates['dhr'] = ''
    templates['dhr-rule'] = ''
    templates['fine'] = 0
    templates['fine block'] = 0
    templates['custom rule'] = 0
    templates['-o-'] = ''
    templates['тнс'] = ''
    templates['errata'] = 0
    templates['центр'] = 0
    templates['праворуч'] = 0
    templates['ліворуч'] = 0
    templates['х-більший'] = 0
    templates['більший'] = 0
    templates['розб'] = 0


    templates['locator'] = 3
    templates['anchor'] = 0
    templates['anchor+'] = 0
    templates['dropinitial'] = 0
    templates['strrepchars'] = ''
    templates['repchars'] = ''

    templates['u'] = 0
    templates['rh'] = 0
    templates['sp'] = 0
    templates['sc'] = 0
    templates['sp-l'] = 0
    templates['sp-r'] = 0
    templates['shift left'] = 0
    templates['shift right'] = 0

    templates['asterism'] = ''
    templates['***'] = ''
    templates['skip'] = ''
    templates['pagename'] = ''
    templates['#ifeq'] = ''
    templates['comment'] = ''

    templates['multicol'] = ''
    templates['multicol-end'] = ''
    templates['multicol-break'] = ''
    templates['img float'] = ''

    templates['нулм параграф'] = ''
    templates['пзвв'] = ''
    templates['-=-'] = ''
    templates['Зоря'] = ''
    templates['зоря/fr'] = ''
    templates['зоря/h'] = 0
    templates['зоря/hl'] = ''
    templates['зоря/f'] = ''
    templates['зоря/cr'] = ''
    templates['зоря/c'] = ''

    templates['hyphenated word start'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return obj['s'] + "-" + obj['e']
        }
        return obj.list[0].toString()
    }
    templates['hyphenated word end'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return obj['s'] + "-" + obj['e']
        }
        return obj.list[0].toString()
    }

    templates.hws = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return obj['s'] + "-" + obj['e']
        }
        return obj.list[0] + "-"
    }
    templates.hwe = 0

    templates.gap = (tmpl, list, parse) => {
        return "\t"
    }
    templates['page break'] = ''
    templates['pline'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list[0].toString() + " "
    }

    templates['dotted toc page listing'] = 0
    templates['--'] = "—"
    templates['макс'] = 0
    templates['макс о'] = 'о'
    templates['макс и'] = 'и'

    templates['include'] = 0
    templates['asterism'] = 0

    templates['toc page listing'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list.join(" ")
    }

    templates['toc line'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.entrytext == undefined && obj.pagetext == undefined) {
            if (obj.list == undefined) {
                return ""
            }
            return obj.list.join(" ") + "\n"
        }
        if (obj.entrytext == undefined) {
            return obj.pagetext
        }
        if (obj.pagetext == undefined) {
            return obj.entrytext
        }
        return obj.entrytext + " " + obj.pagetext
    }

    templates['комаров'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        let all_prefixes = ["p", "pd", "p1", "p1x", "p2", "pe", "px", "r"]

        if (obj.list[0]) {
            for (let prefix of all_prefixes) {
                if (obj.list[0].startsWith(prefix)) {
                    return obj.list.slice(1).join(" ")
                }
            }
        }
        return obj.list[0]
    }

    templates['br'] = "\n"
})

let txt = `
Що я робитиму? До кого<br /><section end="Неофіти"/><noinclude>{{block center/e}}
{{rule|6em|align=left}}
{{reflist}}</noinclude>

{{right|{{larger|''235''}}}}</noinclude>

Къ Тобѣ, Господи, взываю;
{{gap|3em}}На Тебе вповаю!</poem>{{block center/e}}<section end="54"/>
{{dhr}}
<section begin="64"/>{{c|'''{{fine|{{sp|ПСАЛОМЪ}}}} {{larger|64}}.'''}}
{{dhr}}

<noinclude>{{c|— 22 —}}
{{block center/s}}</noinclude><poem>{{block left|offset=1em|Схаменулись нехрещені,
Дивляться — мелькає,
Щось лізе вверх по стовбуру
До самого краю.
От-то ж тая дівчинонька,
Що сонна блудила:
Оттаку-то їй причину
Ворожка зробила!
На самий верх на гілечці
Стала… в серце коле!
Подивилась на всі боки,
Та й лізе до-долу.
Кругом дуба русалоньки
Мовчки дожидали;
Взяли її, сердешную,
Та й залоскотали.
Довго-довго дивувались
На її уроду…
Треті півні — „кукуріку!“ —
Шелеснули в воду.
Защебетав жайворонок,
Угору летючи;
Закувала зозуленька,
На дубу сидячи;
Защебетав соловейко —
Пішла луна гаєм;
Червоніє за горою;
Плугатирь співає.
Чорніє гай над водою,
Де Ляхи ходили;
Засиніли по-над Дніпром
Високі могили;
Пішов шелест по діброві;
Шепчуть густі лози.
А дівчина спить під дубом
При битій дорозі.
Знать, добре спить, що не чує,
Як кує зозуля,}}</poem><noinclude>{{block center/e}}</noinclude>

{{-o-}}<section end="12"/>
{{dhr|2em}}
<section begin="13"/>{{block center/s}}<poem>{{c|'''{{тнс|13.}} Подорож до Єрусалима.'''}}
Межи нашими Жидами
Поголос пустив ся,
Що нїби то в Русалимі
Месіяш родив ся…</poem><section end="13"/><noinclude>{{block center/e}}</noinclude>

{{anchor|24:}}{{c|''Саул у Давидових руках''}}

{{anchor|24:1}}{{dropinitial|24}} А Давид вийшов звідти, і осівся в тверди́нях Ен-Ґеді.

<noinclude>{{rh||{{uc|Перша книга Самуїлова 23, 24}}|375}}</noinclude>і пішов до Давида до Хорешу, і зміцнив його на дусі в Бозі,



{{dhr}}
{{c|'''В НЕВІДОМУ БУДУЧНІСТЬ.'''}}

{{fine block|{{block right|„Ambula ubi vis, quaere quodcumque volueris: et non invenies altiorem viam supra, nec securiorem viam infra, nisi viam sanctae crucis“.|style=width:70%; max-width:24em}}

{{block right|<poem>„(Понад морем) сумно лине
Ключ відлетних журавлів.
Хто з них верне? Хто загине?
Чути їх прощальний спів.“</poem>|offset=2em}}}}

{{c|I.}}

<noinclude></noinclude>

{{c|{{x-larger|{{uc|Померші.}}}}}}


{{c|Я воскресеннє і життє. Хто вірує в мене, коли й умре,<br />жити ме.}}
{{c|{{gap|22em}}Йоан 11, 25.}} 




{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}

{{c|{{bar|30}}}}


{{nop}}<noinclude></noinclude>

{{c|{{sp|Обсяг сей книжочки}}.}}

{{right|стор.}}
{{TOC line||[[Русалка Днѣстровая/Передслівє|Передслівє]]|III.|9}}
{{c|Пѣснѣ народні.}}
{{TOC line||[[Русалка Днѣстровая/Передговор к народним пѣсням|Передговор к народн. пѣсням]]|IX.|9}}
{{TOC line||[[Русалка Днѣстровая/I. Думи и Думки|I. Думи и Думки]]|21|9}}
{{TOC line||II. Обрядові пѣснѣ|&nbsp;|9|symbol=&nbsp;}}
{{TOC line||[[Русалка Днѣстровая/А. Колядки|А. Колядки]]|36|9}}
{{TOC line||[[Русалка Днѣстровая/Б. Гагілки|Б. Гагілки]]|42|9}}
{{TOC line||[[Русалка Днѣстровая/В. Ладканя|В. Ладканя]]|45|9}}
{{c|Складаня.}}
{{TOC line||[[Русалка Днѣстровая/Згадка|Згадка]]|61|9}}
{{TOC line||[[Русалка Днѣстровая/Погоня|Погоня]]|65|9}}
{{TOC line||[[Русалка Днѣстровая/Два вѣночки|Два вѣночки]]|68|9}}
{{TOC line||[[Русалка Днѣстровая/Роспука|Роспука]]|70|9}}
{{TOC line||[[Русалка Днѣстровая/Беснівка|Беснівка]]|71|9}}
{{TOC line||[[Русалка Днѣстровая/Мадей|Мадей]]|72|9}}
{{TOC line||[[Русалка Днѣстровая/Туга за милою|Туга за милою]]|76|9}}
{{TOC line||[[Русалка Днѣстровая/Сумрак вечерний|Сумрак вечерний]]|78|9}}
{{TOC line||[[Русалка Днѣстровая/Жулин и Калина|Жулин и {{errata|калина|Калина}}]], казка|79|9}}
{{TOC line||[[Русалка Днѣстровая/Олена|Олена]], казка|89|9}}
{{c|Переводи.}}
{{TOC line||а. Пѣснѣ народні сербскі:|&nbsp;|9|symbol=&nbsp;}}
{{TOC line||{{gap|1em}}[[Русалка Днѣстровая/Дѣвчина а риба|Дѣвчина а риба]]|103|9}}
{{TOC line||{{gap|1em}}[[Русалка Днѣстровая/Дѣвчина до рожи|Дѣвчина до рожи]]|104|9}}
{{TOC line||{{gap|1em}}[[Русалка Днѣстровая/Пуста дѣвчина|Пуста дѣвчина]]|—|9}}<noinclude>{{block center/e}}</noinclude>

<section begin="c"/>{{Зоря/cr}}
<section end="c"/>

р{{макс о}}въ (и р{{макс и}}въ), військо, дозв{{макс и}}лля

 <noinclude>{{c|2}}
{{Block center/s}}</noinclude><div style="font-family:Cambria,Constantia,serif;">{{include|{{Asterism|2|0.6em}}}}</div><poem>Винъ швидко поробивши човны,
На сине море поспускавъ,
Троянцивъ насадивши повны
И куды очи почухравъ.
Но зла Юнона, суча дочка!
Розкудкудаткалась якъ квочка&nbsp;—
Енея не любила страхъ;
Давно уже вона хотѣла,
Іого щобъ душка полетѣла
У пекло, щобъ и духъ не пахъ.
</poem><div style="font-family:Cambria,Constantia,serif;">{{Asterism|2|0.6em}}</div><poem>Еней болячка бувъ Юнонѣ,
Якъ жорна сердце ѣй давивъ;
Тугійшій бо бувъ отъ супонѣ,
Ни въ чимъ Юноны не просивъ;
А гирьшъ за те ѣй не злюбився,
Що, бачъ, у Трои народився,
И мамою Венерю звавъ;
И що іого покійный дядько
Парисъ, Пріямово дитятко,
Путывочку Венерѣ давъ.
</poem><noinclude>{{Block center/e}}</noinclude>

6. Перечислити до складу Ізлучистого національно-єврейського району сільради: Чубарівську, Озетівську, Красинську, Войкендорфську, Фрайдорфську, Бухариндорфську, Чистопільську, Лошкарівську, Дзержинську, Олександропільську, Ново-Софіївську та залюднені пункти: Острівку Миропільської сільради, Зорю, Зелений, Любимівку та Мардарівку Криничуватської сіль­ради Нікопільського району; Лекертівську сільраду {{Hyphenated word start|s=Криворізь|e=кого}}<section end="33"/><noinclude></noinclude>

<noinclude></noinclude><section begin="33"/>{{Hyphenated word end|s=Криворізь|e=кого}} району; залюднені пункти: Павлопіль, Шевченко, Крутий беріг та Звезду Іванівської сільради Апостолівського району; Пріют, Сорочино та Наталівку Базавлуцької сільради Софіївського району; селищ. Фрайлебен Катеринівської сільради Солонянського району.

7. Перенести центр Ізлучистого району з колонії Ізлучистої до селищ. Чемеринськ.

8. Перейменувати селищ. Чемеринськ на Сталіндорф з відповідним перейменуванням Ізлучистого району на Сталіндорфський.

{{c|II.}}

1. Керівництво роботою щодо розформування районів покласти на урядову комісію в справі ліквідації округ при ВУЦВК.

Проведення на місцях потрібних заходів, що зв'язані з реорганізацією районів, покласти безпосередньо на відповідні районові виконавчі комітети.

2. Районові з'їзди рад провести у межах новоутворених районів.

{{c|III.}}

Цю постанову видається на зміну постанови ВУЦВК та РНК УСРР з 2 вересня 1930 року «[[ЗЗРРСУУ/1930/1/23/Про ліквідацію округ та перехід на двоступневу систему управління|Про ліквідацію округ та перехід на двоступневу систему управління]]» (Зб. Зак. УСРР 1930 року № 23, арт. 225).

{{smaller|Харків, 3 лютого 1931 р.}}

{{smaller|Голова ВУЦВК '''[[w:Петровський Григорій Іванович|Г. Петровський]]'''. Заст. голови РНК УСРР '''[[w:Сербиченко Олександр Калістратович|Сербиченко]]'''. Секретар ВУЦВК '''М. Василенко'''.}}
<section end="33"/>
{{rule|5em}}

<section begin="34"/>
{{c|'''34. Про організацію «Комісії виконання» при Раді народніх комісарів УСРР.'''}}

Щоб забезпечити здійснення поставлених завдань соціялістичного будівництва третього вирішального року п'ятирічки й організувати перевірку фактичного виконання директив Уряду, Всеукраїнський центральний виконавчий комітет і Рада народніх комісарів УСРР вважають за потрібне вжити всіх заходів, щоб посилити боротьбу з хибами державного апарату, а надто боротьбу з бюрократизмом, що зв'язує щораз більшу ініціятиву робітничих мас і трудящих села. При цьому Всеукраїнський центральний виконавчий комітет і Рада народніх комісарів УСРР керуватимуться вказівкою В. І. Леніна про те, щоб «центр ваги перенести на добір людей, на перевірку фактичного виконання».<section end="34"/><noinclude></noinclude>


{{smaller|Харків, дня 3 червня 1925 року.}}

{{rh|||Голова Всеукраїнського Центрального Виконавчого Комітету ''[[w:Петровський Григорій Іванович|Петровський]]''.}}
{{rh|||Заст. Голови Ради Народніх Комісарів УСРР ''[[w:Булат Іван Лазарович|І. Булат]]''.}}
{{rh|||Т. в. об. Секретаря Всеукраїнського Центрального Виконавчого Комітету, Член Президії ВУЦВК'у ''[[w:Угаров Федір Якович|Угаров]]''.}}

{{smaller|Оголошено в «Вістях ВУЦВК» 11 червня 1925 р., ч. 130}}
<section end="237"/>

{{rule|5em}}

<section begin="238"/>
{{c|'''238. Про скасування Гайсинської Округи на Поділлі й зміни адміністраційно-територіяльного поділу Поділля й Київщини.'''}}

Змінюючи постанови свої з 7 березня 1923 року «[[ЗУРРСУУ/1923/1/18-19/Про адміністративно-територіяльний поділ Поділля|Про адміністраційно-територіяльний поділ Поділля]]», «[[ЗУРРСУУ/1923/1/18-19/Про адміністративно-територіяльний поділ Одещини|Про адміністраційно-територіяльний поділ Одещини]]», «[[ЗУРРСУУ/1923/1/18-19/Про адміністративно-територіяльний поділ Київщини|Про {{hws|s=адміністраційно-терито|e=ріяльний}}<section end="238"/>]]<noinclude></noinclude>


{{Комаров|pd|1|Алексѣевъ.}}
{{Комаров|p1|1|а|Что такое украинофильство. Рус. Богатство 1881{{--}}2.}}
{{Комаров|p1|1|б|Еще объ украинофильствѣ. Рус. Бог. 1881{{--}}7.}}
{{Комаров|p1|1|в|Сказка о бѣломъ бычкѣ (Одповідь Петрику{{--}}{{nw|див. № {{Комаров|r|76|}}}}). Рус. Бог. 1881{{--}}12.}}
{{Комаров|pe}}
{{Комаров|pd|2|Андріевскій М.|О подвижныхъ звукахъ в малорусскомъ языкѣ. Ос. 1862{{--}}5.}}
<noinclude></noinclude>{{Комаров|p|1|'''Азбука''' по методѣ Золотова для южно-русскаго края. Полтава. {{nw|1861 р.}} {{nw|ц. 5 к.}}}}\n{{Комаров|p2|Про неі дивись: 1) ''Наські грама́тки''{{--}}158; 2)&nbsp;''А. Кониський''{{--}}Чернигов. Листокъ 1861{{--}}1.}}\n{{Комаров|pe}}\n{{Комаров|p|2|'''{{nw|А. Н.}}'''{{--}}''Своімъ землякамъ хліборобамъ.'' Дві казки. Харьківъ. {{nw|1876 р.}} {{nw|ц. 15 к.}}}}\n{{Комаров|pe}}\n{{Комаров|p|3|'''{{nw|А. С.}}'''{{--}}''Вигадки.'' {{nw|31 ст.}} {{nw|8 ч.}} Москва. {{nw|1860 р.}} {{nw|ц. 25 к.}}}}\n{{Комаров|pe}}\n{{Комаров|p|4|'''{{nw|Александровъ С.}}'''{{--}}дивись: '''Метлинскій'''{{--}}{{Комаров|r|151|б}}.}}{{Комаров|pe}}\n{{Комаров|p|5|'''{{nw|Александровъ В.}}'''}}\n{{Комаров|p1x|5|а|''За Неманъ иду.'' Оперетка {{nw|въ 2 діяхъ}}, зъ нотами. {{nw|X. 1872 р.}} {{nw|ц. 60 к.}} {{nw|500 примірниківъ}}. Друге виданья {{nw|X. 1873 р.}} {{nw|ц. 60 к.}} {{nw|47 ст.}} {{nw|12 ч.}}}}\n{{Комаров|p1|5|б|''Не ходи Грицю на вечерниці.'' Оперета {{nw|въ 4-хъ діяхъ}}, зъ нотами. {{nw|X. 1873 р.}} {{nw|ц. 60 к.}} {{nw|61 ст.}} {{nw|12 ч.}}}}\n{{Комаров|p1x|5|в|''Малоруські співанки.'' (Переклади зъ Лермонтова та Козлова) {{nw|X. 1880 р.}} {{nw|ц. 10 к.}}}}\n{{Комаров|pe}}\n{{Комаров|p|6|'''Андріевичъ'''{{--}}дивись: '''Піскуновъ'''{{--}}{{Комаров|r|188|6}}.}}\n{{Комаров|pe}}\n{{Комаров|p|7|'''Антологія руська.''' Збірникъ найзнаменитшіхъ тво́рівъ руськіхъ поэтівъ. (Збірникъ складайетця перева́жно зъ віршівъ галицькіхъ писателівь, а зъ украінськіхъ маютця вірші: Гулака-Артемовського, {{nw|Ѳ. Верниволі}}, Гетьманця, Глібова, Гребінки. Куліша, Коніського, Костомарова, Кулика, {{nw|А. Могили}}, Перебенді, Руданського, Павлуся, Старицького, {{nw|Чужбинського А.}} и Шевченка) Львівъ. {{nw|1881 р.}} {{nw|ц. 1 р. 50 к.}} {{nw|192 ст.}} {{nw|16 ч.}} Коштомъ Товариства «Дружний Лихваръ» (теперішне «Академичне Братство»)}}\n{{Комаров|p2|Про неі: ''Одесскій Вѣстникъ'' 1881{{--}}195. Библіографія.}}\n{{Комаров|pe}}\n{{Комаров|px|8|'''{{nw|Антоновичъ В. Б.}}''' и '''{{nw|Драгомановъ М. П.}}''' ''Историческія пѣсни малорусскаго народа.'' (Зъ передмовою и поясненьями) {{nw|Т. 1.}} {{nw|К. 1874 р.}} {{nw|ц. 1 р. 50 к.}} {{nw|335 ст.}} {{nw|8 ч.}} {{nw|2000 пр.}} (всіхъ пісе́нь и думъ 69) {{nw|Т. II в. 1.}} {{nw|К. 1876 р.}} {{nw|ц. 80 к.}} {{nw|166 ст.}} {{nw|8 ч.}} {{nw|2000 пр.}} (всіхъ думъ 8).}}\n{{Комаров|p2|1) ''{{nw|Костомаровъ Н.}}''{{--}}Историческая поэзія и новыя ея матетеріалы. Вѣст. Евр. 1874{{--}}12; 2) Веселовскій{{--}}С.-ПБ. Вѣд. 1874{{--}}278 и Древн. и Нов. Россія 1877{{--}}11; 3) ''{{nw|Новицкій И.}}''{{--}}Кіевлянинъ 1874{{--}}100; 4) ''{{nw|Міллеръ О.}}''{{--}}Малорусскія народныя думы. Древ. и Нов. Рос. 1875{{--}}{{nw|3 и 4;}} 5) ''{{nw|Котляревскій А.}}''{{--}}Извѣстія Императорской Академіи Наукъ 1877; 6) {{nw|''Петровъ Н.''}}{{--}}Жур. Кіев. Дух. Академіи 1878—10; 7) {{nw|''Вас. Н.''}}{{--}}Правда 1875 року № 1.—3; 8) ''Рамбо''{{--}}L'ukraine et ses chansons historique. Revue de deux mondes 1875. luin; 9) ''Revista Europea'' 1875—12; 10) ''Saturday Review'' 1875—5; 11) ''Кіев. Телеграфъ'' 1874—101 и 104 и 1875—17. Малорус. литерат. движеніе въ 1874 г.\n}}<noinclude></noinclude>

<noinclude>{{c|{{larger|— 13 —}}}}<br/></noinclude>{{hwe|ства.|пан’ства.}} Каждый чоловік, который жыве ў якім-небуд’ пан’с’тві, повынэн що-небуд’ робыты для добра пан’с’тва, або теж для добра людэй, котрі жывут’ ў пан’с’тві. Так-то людэ тэпер жывут’: ідні куз’няруют’, другі пышут и друкуют, треті ўчат, чэтверті тургуют и так далі, а ўсе що небуд’ доброго роблят\n{{TOC line|chaptertext=|entrytext=|spaces=4|pagetext=|col4text=}}\n{{TOC line|chaptertext=|entrytext=|spaces=4|pagetext=|col4text=}}\n{{TOC line|chaptertext=|entrytext=|spaces=4|pagetext=|col4text=}}\n<section begin="br7"/><section end="br7"/>\n\n\n<section begin="br8"/><section end="br8"/>\n{{c|V. {{uc|О думках.}}}}\n\n\nНародні піс’ні й думкы найкращі бувают у того народа, который довго и сыл’но борэц’ця з другымы народамы. Такый народ и наш: він нэборак довго и сыл’нэ боровся с татарвою и з ляшні̂ою. Думкы и піс’ні і̂ого гарно говорят’ о тім борот’ті. С цілоі славъянщыны нас’кі піс’ні, після сербскых, самі найкращі. Мы прыточылы дві піс’ні: ідну з борот’тя татарс’кого, а другу з ляц’кого. Пры борот’ті с татарвою нашым прапрадідам треба було часто плываты по мору: от и ў<noinclude></noinclude>

Гетьман козацкий [[w:Петро Сагайдачний|{{sp|Сагайдачний}}]] був добрим патріотом.

<noinclude></noinclude>

{{rule|15em}}
{{c|''Всі права застережені.''}}
{{rule|15em}}
{{dhr|10em}}
{{rule|35em}}
{{c|НАКЛАДОМ<br />КРАЄВОГО СОЮЗА КРЕДИТОВОГО У ЛЬВОВІ.}}
<includeonly>{{page break|label=}}
<div id="box_menu" class="headertemplate">
<p><span class="m_item">[[/I/]]</span>•<span class="m_item">[[/II/]]</span>•<span class="m_item">[[/III/]]</span>•<span class="m_item">[[/IV/]]</span></p>
<p><span class="m_item">[[/V/]]</span>•<span class="m_item">[[/VI/]]</span>•<span class="m_item">[[/VII/]]</span>•<span class="m_item">[[/VIII/]]</span></p>
<p><span class="m_item">[[/IX/]]</span>•<span class="m_item">[[/X/]]</span>•<span class="m_item">[[/XI/]]</span>•<span class="m_item">[[/XII/]]</span></p>
<p><span class="m_item">[[/XIII/]]</span>•<span class="m_item">[[/XIV/]]</span>•<span class="m_item">[[/XV/]]</span>•<span class="m_item">[[/XVI/]]</span></p>
<p><span class="m_item">[[/XVII/]]</span>•<span class="m_item">[[/XVIII/]]</span>•<span class="m_item">[[/XIX/]]</span>•<span class="m_item">[[/XX/]]</span></p>
<p><span class="m_item">[[/XXI/]]</span>•<span class="m_item>[[/XXII/]]</span>•<span class="m_item">[[/XXIII/]]</span></p>
</div>
</includeonly><noinclude></noinclude>

[[File:Taras Shevchenko selfportrait oil 1840.jpg|thumb|center|upright=2|ТАРАС ШЕВЧЕНКО<br/>В РОЦІ ВИХОДУ В СВІТ ПЕРШОГО »КОБЗАРЯ«.<br/>Автопортрет 1840 р.]]
[[File:Taras Shevchenko selfportrait oil 1840.jpg|thumb|center|upright=2|{{c|ТАРАС ШЕВЧЕНКО<br/>В РОЦІ ВИХОДУ В СВІТ ПЕРШОГО »КОБЗАРЯ«.<br/>Автопортрет 1840 р.}}]]
`

txt = `<noinclude></noinclude>[[File:Taras Shevchenko selfportrait oil 1840.jpg|thumb|center|upright=2|{{c|ТАРАС ШЕВЧЕНКО<br/>В РОЦІ ВИХОДУ В СВІТ ПЕРШОГО »КОБЗАРЯ«.<br/>Автопортрет 1840 р.}}]]<noinclude></noinclude>`

// let doc = await wtf.fetch('Toronto Raptors')
// let coach = doc.infobox().get('coach')
// for (let s of wtf(txt).sentences()) {
//     console.log(s.text())
// }
// console.log(wtf(txt).sentences()) //'Darko Rajaković'

function stripHtmlTags(wikitext) {
    return wikitext.replace(/<br.*(\/)?>/g, ' ').replace(/<[^>]+>/g, '');
}

function stripImageLinks(wikitext) {
    return wikitext.replace(
        /\[\[(?:Файл|Зображення|File|Image):[^\[]*?\]\]/gi,
        ''
    );
}

txt = stripImageLinks(txt);
txt = stripHtmlTags(txt);
txt = txt.replace("{{sp|Ржепецький]]}}", "{{sp|Ржепецький}}]]").replace("{{sp|Сагайдачний]]}}", "{{sp|Сагайдачний}}]]")


let doc = wtf(txt, {
    templateFallbackFn: (tmpl, list, parse) => {
        let obj = parse(tmpl) //or do a custom regex
        // console.log(obj)
        list.push(obj)
        return '[unsupported template]' // or return null to ignore this template
    },
})

// for (let s of doc.paragraphs()) {
//     // console.log(s.sentences().map(s => s.text()))
//     console.log(s.text())
// }

// for (let r of doc.references()) {
//     let r_wiki = r.json()['inline'].text()
//     let clean_r = wtf(r_wiki).sentences().map(s => s.text()).join(' ')
//     console.log(clean_r)
// }

const paragraphs = doc.paragraphs().map(s => s.text());

const references = doc.references().map(r => r.json()['inline'].text()).map(r => wtf(r).sentences().map(s => s.text()).join('\n'))

// join sentences with \n
const text_clean = [...paragraphs, ...references].join('\n')

console.log(text_clean)