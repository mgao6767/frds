//! A firm's name read into parts: the words that tell it apart, its legal
//! form, its descriptors ("Holdings", "International") and the noise around
//! them. Rules only, and small lists that ship with the engine.

use deunicode::deunicode;

/// A name, read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Name {
    /// The distinctive words, in order, abbreviations spelled out.
    pub words: Vec<String>,
    /// The legal form, as one of the families in the lexicon, if the name has one.
    pub legal: Option<&'static str>,
    /// Descriptors and places, sorted and deduplicated.
    pub descriptors: Vec<&'static str>,
    /// The distinctive words joined with nothing between them, so "Wal Mart"
    /// and "Walmart" meet.
    pub joined: String,
    /// The first letters of the distinctive words and descriptors, for "IBM".
    pub initials: String,
}

/// Legal forms, each with the family it belongs to. Forms in one family say
/// the same thing; forms in different families of one group are compatible.
#[cfg(test)]
const OLD_LEGAL: &[(&str, &str)] = &[
    ("inc", "inc"), ("incorporated", "inc"), ("corp", "inc"), ("corporation", "inc"),
    ("co", "inc"), ("company", "inc"), ("cos", "inc"), ("companies", "inc"), ("cie", "inc"),
    ("ltd", "ltd"), ("limited", "ltd"), ("plc", "ltd"), ("pty", "ltd"), ("pte", "ltd"),
    ("llc", "llc"), ("lc", "llc"),
    ("lp", "lp"), ("llp", "lp"), ("partnership", "lp"),
    ("ag", "ag"), ("gmbh", "ag"), ("kg", "ag"), ("se", "ag"),
    ("sa", "sa"), ("sarl", "sa"), ("sas", "sa"), ("spa", "sa"), ("srl", "sa"), ("nv", "sa"), ("bv", "sa"),
    ("ab", "ab"), ("asa", "ab"), ("oyj", "ab"), ("oy", "ab"),
    ("kk", "kk"),
];

/// Families that may describe the same firm written differently: a US company
/// is "Inc", "Corp" or "Co" and sometimes "Ltd" abroad.
fn compatible(a: &str, b: &str) -> bool {
    let group = |f: &str| match f {
        "inc" | "ltd" | "kk" => 0,
        "llc" | "lp" => 1,
        "ag" | "sa" | "ab" => 2,
        _ => 3,
    };
    group(a) == group(b)
}

/// Descriptors and places: words that say what kind of firm, or where, and
/// which differ between two records of one firm more often than its name.
#[cfg(test)]
const OLD_DESCRIPTORS: &[(&str, &str)] = &[
    ("holdings", "holdings"), ("holding", "holdings"), ("hldgs", "holdings"), ("hldg", "holdings"),
    ("group", "group"), ("grp", "group"),
    ("international", "international"), ("intl", "international"), ("internat", "international"),
    ("industries", "industries"), ("inds", "industries"), ("industry", "industries"),
    ("enterprises", "enterprises"), ("enterprise", "enterprises"), ("ent", "enterprises"),
    ("worldwide", "worldwide"), ("global", "global"),
    ("usa", "usa"), ("us", "usa"), ("america", "usa"), ("uk", "uk"), ("canada", "canada"),
    ("new", "new"), ("old", "old"), ("del", "delaware"), ("delaware", "delaware"),
];

/// Abbreviations spelled out, so "Natl" meets "National".
#[cfg(test)]
const OLD_ABBREVIATIONS: &[(&str, &str)] = &[
    ("mfg", "manufacturing"), ("manuf", "manufacturing"), ("natl", "national"), ("nat", "national"),
    ("assn", "association"), ("assoc", "associates"), ("bk", "bank"), ("bancorporation", "bancorp"),
    ("svcs", "services"), ("svc", "services"), ("serv", "services"), ("sys", "systems"),
    ("tech", "technology"), ("techs", "technologies"), ("mgmt", "management"), ("mgt", "management"),
    ("comm", "communications"), ("comms", "communications"), ("commun", "communications"),
    ("ctr", "center"), ("centre", "center"), ("dev", "development"), ("elec", "electric"),
    ("pharm", "pharmaceuticals"), ("pharma", "pharmaceuticals"), ("pharmaceutical", "pharmaceuticals"),
    ("fin", "financial"), ("finl", "financial"), ("finance", "financial"), ("svgs", "savings"), ("sav", "savings"),
    ("amer", "american"), ("bros", "brothers"), ("labs", "laboratories"), ("lab", "laboratories"),
    ("prods", "products"), ("prod", "products"), ("chem", "chemical"), ("chems", "chemicals"),
    ("eng", "engineering"), ("engr", "engineering"), ("equip", "equipment"), ("invt", "investment"),
    ("invts", "investments"), ("inv", "investment"), ("res", "resources"), ("resrcs", "resources"),
    ("tel", "telephone"), ("teleg", "telegraph"), ("trans", "transportation"), ("transn", "transportation"),
    ("util", "utilities"), ("utils", "utilities"), ("ins", "insurance"), ("insur", "insurance"),
    ("mtg", "mortgage"), ("pete", "petroleum"), ("petrol", "petroleum"), ("ry", "railway"), ("rr", "railroad"),
    ("st", "saint"), ("ste", "saint"), ("mt", "mount"), ("ft", "fort"), ("no", "north"), ("so", "south"),
    ("hosp", "hospital"), ("med", "medical"), ("electrs", "electronics"), ("electr", "electronics"),
    ("entmt", "entertainment"), ("info", "information"), ("instr", "instruments"),
    ("sci", "scientific"), ("ctl", "control"), ("dist", "distribution"),
];

/// What follows a legal form in a vendor's record and is no part of the
/// name: the state a US firm is incorporated in ("E M C CORP MA", "RENT A
/// CENTER INC DE"), a share class ("CL A"), and markers such as "REDH" or
/// "ADR".
#[cfg(test)]
const OLD_TAGS: &[&str] = &[
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "dc", "fl", "ga", "hi", "id", "il", "in", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn",
    "ms", "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "pr", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va",
    "wa", "wv", "wi", "wy", "ala", "ariz", "ark", "calif", "cal", "colo", "conn", "del", "delaware", "fla", "ill", "ind", "kan", "kans", "mass",
    "mich", "minn", "miss", "mont", "neb", "nebr", "nev", "okla", "ore", "oreg", "penn", "tenn", "tex", "wash", "wis", "wisc", "wyo", "ohio",
    "iowa", "utah", "maine", "idaho", "cl", "class", "redh", "adr", "ads", "spon", "sponsored", "pre", "amend", "amended", "unit", "units",
    "old", "new",
];

/// Words that say nothing about which firm it is.
#[cfg(test)]
const OLD_NOISE: &[&str] = &["the", "of", "and", "a", "an", "et", "und", "y", "formerly", "fka", "dba", "aka"];

use crate::knowledge::lookup;

/// The base pack's words.
fn v() -> &'static crate::knowledge::Vocab {
    &crate::knowledge::base().vocab
}

/// The text of a name, cleaned: Latin letters, lower case, "&" as "and",
/// apostrophes gone, initials with dots joined ("J.P." as "jp"), and every
/// other mark a space.
pub fn clean(raw: &str) -> String {
    let s = deunicode(raw).to_lowercase().replace('&', " and ").replace('@', "at");
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\'' || c == '`' {
            i += 1;
            continue;
        }
        if c == '.' {
            // A dot between single letters joins them: "j.p." reads "jp".
            let before = i >= 1 && chars[i - 1].is_alphanumeric() && (i < 2 || !chars[i - 2].is_alphanumeric());
            let after = i + 1 < chars.len() && chars[i + 1].is_alphanumeric() && (i + 2 >= chars.len() || !chars[i + 2].is_alphanumeric());
            if before && after {
                i += 1;
                continue;
            }
            out.push(' ');
            i += 1;
            continue;
        }
        out.push(if c.is_alphanumeric() { c } else { ' ' });
        i += 1;
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Reads a raw name into its parts.
pub fn read(raw: &str) -> Name {
    let cleaned = clean(raw);
    let tokens: Vec<&str> = cleaned.split(' ').filter(|t| !t.is_empty()).collect();
    let mut words: Vec<String> = Vec::new();
    let mut legal = None;
    let mut descriptors: Vec<&'static str> = Vec::new();
    let mut initials = String::new();
    // "l l c", "s a", "n v" and the like, written with spaces.
    let mut joined_tokens: Vec<String> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if i + 2 < tokens.len() && tokens[i].len() == 1 && tokens[i + 1].len() == 1 && tokens[i + 2].len() == 1 {
            let three = format!("{}{}{}", tokens[i], tokens[i + 1], tokens[i + 2]);
            if lookup(&v().legal, &three).is_some() {
                joined_tokens.push(three);
                i += 3;
                continue;
            }
        }
        if i + 1 < tokens.len() && tokens[i].len() == 1 && tokens[i + 1].len() == 1 {
            let two = format!("{}{}", tokens[i], tokens[i + 1]);
            if lookup(&v().legal, &two).is_some() && i > 0 {
                joined_tokens.push(two);
                i += 2;
                continue;
            }
        }
        // Single letters in a run are initials: "E M C", "R S A", "J P".
        if tokens[i].len() == 1 && i + 1 < tokens.len() && tokens[i + 1].len() == 1 && tokens[i].chars().all(|c| c.is_ascii_alphabetic()) {
            let mut j = i;
            let mut run = String::new();
            while j < tokens.len() && tokens[j].len() == 1 && tokens[j].chars().all(|c| c.is_ascii_alphabetic()) {
                run.push_str(tokens[j]);
                j += 1;
            }
            // Not the letters of a legal form at the end ("... S A").
            if !(j == tokens.len() && lookup(&v().legal, &run[run.len().saturating_sub(2)..]).is_some() && i > 0) || run.len() > 3 {
                joined_tokens.push(run);
                i = j;
                continue;
            }
        }
        joined_tokens.push(tokens[i].to_string());
        i += 1;
    }
    // What follows the last legal form is a vendor's tag when every token
    // there is one ("INC DE", "CORP CL A"): it is dropped.
    let last_legal = joined_tokens.iter().enumerate().skip(1).rfind(|(_, t)| lookup(&v().legal, t).is_some()).map(|(k, _)| k);
    if let Some(k) = last_legal {
        if k + 1 < joined_tokens.len() && joined_tokens[k + 1..].iter().all(|t| v().tags.contains(&t.as_str()) || t.len() == 1) {
            let tail: Vec<String> = joined_tokens[k + 1..].iter().filter(|t| *t == "new" || *t == "old").cloned().collect();
            joined_tokens.truncate(k + 1);
            joined_tokens.extend(tail);
        }
    }
    let n = joined_tokens.len();
    for (i, t) in joined_tokens.iter().enumerate() {
        let t = t.as_str();
        if v().noise.contains(&t) {
            continue;
        }
        // A legal form is never the first word: "Co-Op Bank" keeps its "co".
        if i > 0 {
            if let Some(f) = lookup(&v().legal, t) {
                // "Company" in the middle of a name ("The Gap Company Stores")
                // still reads as a legal form; the last one wins.
                legal = Some(f);
                continue;
            }
        }
        // A descriptor is never the only word, and never the first of several
        // unless it is a place ("American" stays a word; "USA Truck" keeps "usa").
        if i > 0 || n == 1 {
            if let Some(d) = lookup(&v().descriptors, t) {
                if i > 0 {
                    descriptors.push(d);
                    initials.push(d.chars().next().unwrap_or(' '));
                    continue;
                }
            }
        }
        let w = lookup(&v().abbreviations, t).unwrap_or(t);
        initials.push(w.chars().next().unwrap_or(' '));
        words.push(w.to_string());
    }
    // A name that was all legal form and descriptors keeps them as words.
    if words.is_empty() {
        words = joined_tokens.iter().filter(|t| !v().noise.contains(&t.as_str())).cloned().collect();
        descriptors.clear();
        legal = None;
    }
    descriptors.sort_unstable();
    descriptors.dedup();
    let joined = words.concat();
    Name { words, legal, descriptors, joined, initials }
}

/// The names one raw name holds: the name itself, and any other it gives in
/// square brackets ("Royal Bank of Scotland Plc [RBS]") or after "formerly",
/// "fka", "dba" or "aka". Round brackets stay: "Morgan (J P) & Co" is one name.
pub fn aliases(raw: &str) -> Vec<String> {
    let mut main = String::new();
    let mut others = Vec::new();
    let mut rest = raw;
    while let Some(open) = rest.find('[') {
        main.push_str(&rest[..open]);
        match rest[open..].find(']') {
            Some(close) => {
                others.push(rest[open + 1..open + close].to_string());
                rest = &rest[open + close + 1..];
            }
            None => {
                others.push(rest[open + 1..].to_string());
                rest = "";
            }
        }
    }
    main.push_str(rest);
    // "Acme Inc (formerly Widget Corp)", "Acme Inc fka Widget Corp".
    let lower = main.to_lowercase();
    let markers = ["formerly known as", "formerly", "f/k/a", "fka", "d/b/a", "dba", "a/k/a", "aka"];
    let mut cut: Option<(usize, usize)> = None;
    for m in markers {
        let mut from = 0;
        while let Some(p) = lower[from..].find(m) {
            let p = from + p;
            let before = lower[..p].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
            let after = lower[p + m.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
            if before && after && p > 0 {
                if cut.is_none_or(|(q, _)| p < q) {
                    cut = Some((p, m.len()));
                }
                break;
            }
            from = p + m.len();
        }
    }
    if let Some((p, len)) = cut {
        let tail = main[p + len..].trim_matches(|c: char| c == ')' || c == ':' || c == ',' || c.is_whitespace()).to_string();
        let mut head = main[..p].trim_end().to_string();
        if head.ends_with('(') {
            head.pop();
        }
        others.push(tail);
        main = head;
    }
    let mut out = vec![main.trim().to_string()];
    for o in others {
        let o = o.trim().to_string();
        if !read(&o).words.is_empty() && !out.contains(&o) {
            out.push(o);
        }
    }
    out
}

/// How two legal forms compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Legal {
    Same,
    Compatible,
    Conflict,
    Absent,
}

pub fn legal(a: &Name, b: &Name) -> Legal {
    match (a.legal, b.legal) {
        (Some(x), Some(y)) if x == y => Legal::Same,
        (Some(x), Some(y)) if compatible(x, y) => Legal::Compatible,
        (Some(_), Some(_)) => Legal::Conflict,
        _ => Legal::Absent,
    }
}

/// How the descriptors compare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Descriptors {
    Same,
    Extra,
    Conflict,
}

pub fn descriptors(a: &Name, b: &Name) -> Descriptors {
    if a.descriptors == b.descriptors {
        return Descriptors::Same;
    }
    let sub = |x: &[&str], y: &[&str]| x.iter().all(|d| y.contains(d));
    if sub(&a.descriptors, &b.descriptors) || sub(&b.descriptors, &a.descriptors) {
        Descriptors::Extra
    } else {
        Descriptors::Conflict
    }
}

/// A word's stem for comparing: a plural "s" dropped from longer words.
pub fn stem(w: &str) -> &str {
    if w.len() > 4 && w.ends_with('s') && !w.ends_with("ss") {
        &w[..w.len() - 1]
    } else {
        w
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_base_pack_holds_the_lists_it_replaced() {
        let v = v();
        assert_eq!(v.legal, OLD_LEGAL.to_vec());
        assert_eq!(v.descriptors, OLD_DESCRIPTORS.to_vec());
        assert_eq!(v.abbreviations, OLD_ABBREVIATIONS.to_vec());
        assert_eq!(v.tags, OLD_TAGS.to_vec());
        assert_eq!(v.noise, OLD_NOISE.to_vec());
    }

    use super::*;

    #[test]
    fn a_name_is_read_into_parts() {
        let n = read("The J.P. Morgan Chase & Co.");
        assert_eq!(n.words, vec!["jp", "morgan", "chase"]);
        assert_eq!(n.legal, Some("inc"));
        let n = read("Acme Hldgs Intl, L.L.C.");
        assert_eq!(n.words, vec!["acme"]);
        assert_eq!(n.descriptors, vec!["holdings", "international"]);
        assert_eq!(n.legal, Some("llc"));
        let n = read("Société Générale SA");
        assert_eq!(n.words, vec!["societe", "generale"]);
        assert_eq!(n.legal, Some("sa"));
        assert_eq!(read("Wal-Mart Stores Inc").joined, read("Walmart Stores").joined);
        assert_eq!(read("Natl Mfg Co").words, vec!["national", "manufacturing"]);
        assert_eq!(read("Macy's").words, vec!["macys"]);
    }

    #[test]
    fn other_names_are_read_out_of_a_name() {
        assert_eq!(aliases("Royal Bank of Scotland Plc [RBS]"), vec!["Royal Bank of Scotland Plc", "RBS"]);
        assert_eq!(aliases("Acme Inc (formerly Widget Corp)"), vec!["Acme Inc", "Widget Corp"]);
        assert_eq!(aliases("Acme Inc fka Widget Corp"), vec!["Acme Inc", "Widget Corp"]);
        assert_eq!(aliases("Morgan (J P) & Co"), vec!["Morgan (J P) & Co"]);
        assert_eq!(aliases("Akamai Technologies"), vec!["Akamai Technologies"]);
    }

    #[test]
    fn a_name_of_only_descriptors_keeps_them() {
        assert_eq!(read("Holdings Inc").words, vec!["holdings"]);
        assert_eq!(read("Co-Op Bank").words, vec!["co", "op", "bank"]);
    }

    #[test]
    fn legal_forms_and_descriptors_compare() {
        assert_eq!(legal(&read("Acme Inc"), &read("Acme Corporation")), Legal::Same);
        assert_eq!(legal(&read("Acme Inc"), &read("Acme Ltd")), Legal::Compatible);
        assert_eq!(legal(&read("Acme Inc"), &read("Acme LLC")), Legal::Conflict);
        assert_eq!(legal(&read("Acme Inc"), &read("Acme")), Legal::Absent);
        assert_eq!(descriptors(&read("Acme Holdings"), &read("Acme")), Descriptors::Extra);
        assert_eq!(descriptors(&read("Acme Holdings"), &read("Acme Group")), Descriptors::Conflict);
    }
}
