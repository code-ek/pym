//! pym-trace2sim IN.trc OUT.pymt : convert a runtime routing trace (PYMTRC01) to the simulator format (PYMTR001).
//! Then:  pymsim info OUT.pymt   and   pymsim run --trace OUT.pymt --quick
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 2 {
        eprintln!("usage: pym-trace2sim IN.trc OUT.pymt");
        std::process::exit(2);
    }
    match pym_engine::traces::runtime_trace_to_sim(std::path::Path::new(&a[0]), "pym-runtime trace") {
        Ok(tr) => {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&a[1]).expect("create output"));
            tr.write(&mut f).expect("write");
            println!("converted {} tokens ({} decode) in {} sessions", tr.n_tokens(), tr.n_decode(), tr.n_sessions());
        }
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
