import wtf from 'wtf_wikipedia'
import readline from 'readline'

function capitalizeFirstLetter(string) {
    if (typeof string !== 'string' || string.length === 0) {
        return ''; // Handle empty or non-string input
    }
    return [string.charAt(0).toUpperCase(), string.slice(1)].join('');
}

// Apply the same extensions as in index.js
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
    templates['x-larger block/s'] = 0
    templates['x-larger block/e'] = 0
    templates['larger'] = 0
    templates['larger block'] = 0
    templates['larger block/s'] = 0
    templates['larger block/e'] = 0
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
    templates['br'] = ''
    templates['hi'] = 0
    templates['hi/s'] = 0
    templates['hi/e'] = 0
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
    templates['left-c'] = 0
    templates['float right'] = 0
    templates['float right/e'] = 0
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
    templates['noerrata'] = 2
    templates['центр'] = 0
    templates['праворуч'] = 0
    templates['ліворуч'] = 0
    templates['підпис'] = ''
    templates['х-більший'] = 0
    templates['більший'] = 0
    templates['розб'] = 0
    templates['fine block/s'] = 0
    templates['fine block/e'] = 0
    templates['runningheader'] = 0
    templates['span'] = ''
    templates['hidden begin'] = ''
    templates['hidden end'] = ''
    templates['background'] = 1

    templates['razr'] = 3
    templates['exclude'] = ''
    templates['include'] = ''
    templates['locator'] = 3
    templates['локатор'] = 3
    templates['anchor'] = 0
    templates['anchor+'] = 0
    templates['dropinitial'] = 0
    templates['strrepchars'] = ''
    templates['repchars'] = ''

    templates['u'] = 0
    templates['l2s'] = 0
    templates['rh'] = 0
    templates['sp'] = 0
    templates['sc'] = 0
    templates['sp-l'] = 0
    templates['sp-r'] = 0
    templates['shift left'] = 0
    templates['shift right'] = 0
    templates['hebrew'] = 0

    templates['asterism'] = ''
    templates['***'] = ''
    templates['skip'] = ''
    templates['pagename'] = ''
    templates['#ifeq'] = ''
    templates['#lst'] = ''
    templates['comment'] = ''

    templates['multicol'] = ''
    templates['multicol-end'] = ''
    templates['multicol-break'] = ''
    templates['img float'] = ''

    templates['примітки'] = ''
    templates['нулм параграф'] = ''
    templates['макс'] = 0
    templates['макс о'] = 'о'
    templates['макс и'] = 'и'
    templates['макс і'] = 'і'
    templates['пзвв'] = ''
    templates['-=-'] = ''
    templates['зоря'] = ''
    templates['зоря/fr'] = ''
    templates['зоря/h'] = 0
    templates['зоря/hl'] = ''
    templates['зоря/f'] = ''
    templates['зоря/cr'] = ''
    templates['зоря/c'] = ''

    templates['укбл/removed-photo'] = 0
    templates['укбл/reference-source'] = 0
    templates['укбл/link-in'] = 1
    templates['укбл/link-out'] = 1
    templates['укбл/define-article-head'] = 1
    templates['укбл/article-foot-begin'] = ''
    templates['укбл/article-foot-end'] = ''
    templates['укбл/article-foot-item-begin'] = ''
    templates['укбл/article-foot-item-end'] = ''
    templates['укбл/article-foot-item-end-last'] = ''
    templates['укбл/page-begin'] = ''
    templates['укбл/page-end'] = ''
    templates['укбл/page-column-begin'] = ''
    templates['укбл/page-column-end'] = ''
    templates['укбл/page-margin-begin'] = ''
    templates['укбл/page-margin-end'] = ''
    templates['укбл/define-source'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)

        return obj.list.join("—")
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
    templates['комаров/pd'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)

        return obj.list.join(" ")
    }
    templates['комаров/p'] = 0

    templates['комаров/p1'] = 0
    templates['комаров/p1x'] = 0
    templates['комаров/p2'] = 0
    templates['комаров/pe'] = 0
    templates['комаров/px'] = 0
    templates['комаров/r'] = 0
    templates['law-sign'] = 0
    templates['menuitems'] = ''

    templates['нерозбірливо'] = 0
    templates['павловський/глава'] = 0
    templates['павловський/td'] = 0
    templates['павловський/td-solid'] = 0
    templates['павловський/border-hidden'] = 0
    templates['павловський/у'] = 0
    templates['павловський/з'] = 0
    templates['павловський/c'] = 0
    templates['павловський/зк1'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list[0].toString()
    }
    templates['павловський/зк2'] = 0
    templates['павловський/ун'] = 0
    templates['павловський/унк'] = 0
    templates['павловський/унп'] = 0
    templates['іо'] = 0
    templates['абзац'] = '\n'

    templates['червоний'] = ''
    templates['потрібне зображення'] = ''

    templates['hanging indent/s'] = ''
    templates['hanging indent/e'] = ''

    templates['iwpages'] = ''
    templates['зуррсуу'] = 4
    templates['#ifexpr'] = ''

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

    templates['marginnote'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj['text']
    }

    templates['hw'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list[0] + obj.list[2]
    }

    templates.hws = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return obj['s'] + "-" + obj['e']
        }
        return obj.list[0] + "-"
    }
    templates.hwe = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.list == undefined) {
            return obj['s'] + "-" + obj['e']
        }
        return obj.list[0] + "-"
    }

    templates.gap = (tmpl, list, parse) => {
        return "\t"
    }
    templates['page break'] = ''
    templates['pline'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list[0].toString() + " "
    }

    templates['dotted toc page listing'] = 0
    templates['dotted toc page listing/top'] = 0
    templates['dotted toc page listing/suspend'] = ''
    templates['dotted toc page listing/resume'] = ''
    templates['dotted toc page listing/bottom'] = 0
    templates['--'] = "—"

    templates['toc page listing'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        return obj.list.join(" ")
    }

    templates['#section'] = ''

    templates['wmua-annualreport-2015'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)

        return obj.list.join(" ")
    }

    templates['toc line'] = (tmpl, list, parse) => {
        let obj = parse(tmpl)
        if (obj.entrytext == undefined && obj.pagetext == undefined) {
            if (obj.list == undefined) {
                return ""
            }
            return obj.list.join(" ")
        }
        if (obj.entrytext == undefined) {
            return obj.pagetext
        }
        if (obj.pagetext == undefined) {
            return obj.entrytext
        }
        return obj.entrytext + " " + obj.pagetext
    }
})

function stripImageLinks(wikitext) {
    return wikitext.replace(
        /\[\[(?:Файл|Зображення|File|Image):[^\[]*?\]\]/gi,
        ''
    );
}

function stripPageReferences(wikitext) {
    return wikitext.replace(
        /\{\{Сторінка:[^\[]*?\}\}/gi,
        ''
    );
}

function stripHtmlTags(wikitext) {
    return wikitext.replace(/<br.*(\/)?>/g, ' ').replace(/<[^>]+>/g, '');
}

const rl = readline.createInterface({
    input: process.stdin,
    output: process.stdout,
    terminal: false
});

rl.on('line', (line) => {
    if (!line) return;
    try {
        const input = JSON.parse(line);
        let text = stripImageLinks(input.text || "");
        text = stripPageReferences(text);
        text = stripHtmlTags(text);
        text = text.replace("{{sp|Ржепецький]]}}", "{{sp|Ржепецький}}]]").replace("{{sp|Сагайдачний]]}}", "{{sp|Сагайдачний}}]]")

        const doc = wtf(text, {
            templateFallbackFn: (tmpl, list, parse) => {
                let obj = parse(tmpl)
                // console.error(obj) // Log to stderr if needed
                list.push(obj)
                return `[UNSUPPORTED TEMPLATE: ${tmpl}]`
            }
        });

        const paragraphs = doc.paragraphs().map(s => s.text());

        const references = doc.references().map(r => r.json()['inline'].text()).map(r => wtf(r).sentences().map(s => s.text()).join('\n'))

        // join sentences with \n
        const text_clean = [...paragraphs, ...references].join('\n')

        // We output a single line of JSON
        console.log(JSON.stringify({ text_clean }));
    } catch (e) {
        // Send error as JSON
        console.log(JSON.stringify({ error: e.message }));
    }
});
