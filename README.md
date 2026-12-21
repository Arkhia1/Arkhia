# Arkhia

Arkhia is a techno-archaeological project that aims to accurately locate graves in urban environments.

To do so, it uses a Bayesian fusion engine for ground-penetrating radar. The engine reconstructs what lies beneath a street and assigns calibrated probabilities to its estimates.


## Architecture
![](media/Arkhia-explication-en.png) 



The engine combines two types of data: information that is already available (cadastral records, underground utility maps, etc.) and new ground-penetrating radar measurements. 

The Bayesian engine fuses these data.

Supervision is handled by an AI through an API.

The intended output is a 3D representation of the subsurface showing graves or other archaeological features, along with the uncertainty associated with their locations.


![](media/Graves-founding.jpg)


The system has been tested only on simulated streets. No results have yet been obtained at a real site.


Check: (stable Rust, Python 3.12 or later)

```
./scripts/check.sh 
```

Run: 

```
cargo run --release --manifest-path kernel/Cargo.toml --bin gpr2077 -- help
```


**This repository is under development.**

License

Unlicense (public domain).
