from pathlib import Path
import re
import pandas as pd
import click
from rapidfuzz import process, fuzz

def normalize_name(name: str, is_text: bool = False) -> str:
    name = Path(name).name
    if "." in name and is_text:
        name = name[:name.rindex(".")] # drop last extension on text files only
    
    name = re.sub(r'''[\`'ʹ]+''', '', name)
    name = re.sub(r'''[_\(\)\.]+''', ' ', name)
    name = re.sub(r'\s', '_', name)
    name = re.sub(r'(^|_)(\d)(?=_|$)', r'\g<1>0\2', name)
    name = name.strip().lower()

    if "khrystyna" in name and "pankiv" in name:
        kp_len = len("khrystyna_pankiv")
        name = "pankiv khrystyna" + name[kp_len:]
    
    if "bado" in name and "natalia" in name and "lustivka" in name:
        name = name.replace("lustivka", "lust5")

    if "dunaevska" in name:
        # there are two sets of texts for this person
        # 4 for Kateryna and 4 for Katerina
        # but images are named for Kateryna and named in sequential order
        # meanwhile texts have different indexation
        if "katerina" in name:
            name = name.replace("katerina", "kateryna")
        elif is_text and "kateryna" in name:
            index = int(name[-1])
            index += 4
            name = name[:-1] + str(index)

    return name

@click.command()
@click.option('--root-dir', type=click.Path(exists=True, file_okay=False, path_type=Path), default=Path("."), help="Project root directory.")
def main(root_dir: Path):
    data_dir = root_dir / "data" / "lysty"
    images_dir = data_dir / "images"
    texts_dir = data_dir / "texts"

    if not images_dir.exists() or not texts_dir.exists():
        click.echo(f"Error: Data directories not found at {data_dir}", err=True)
        return

    image_folders = [p.name for p in images_dir.iterdir() if p.is_dir()]
    text_files = [p.name for p in texts_dir.iterdir() if p.is_file()]

    click.echo(f"Found {len(image_folders)} image folders and {len(text_files)} text files.")

    text_map = {}
    for f in text_files:
        norm = normalize_name(f, is_text=True)
        if norm in text_map:
            click.echo(f"WARN: Collision '{f}' vs '{text_map[norm]}'", err=True)
        text_map[norm] = f
    
    normalized_texts = list(text_map.keys())
    all_candidates = []
    
    for img_folder in image_folders:
        matches = process.extract(
            normalize_name(img_folder, is_text=False), 
            normalized_texts, 
            scorer=fuzz.ratio,
            score_cutoff=80,
            limit=5
        )
        for norm_text, score, _ in matches:
             all_candidates.append({
                 "image_folder": img_folder,
                 "norm_img": normalize_name(img_folder, is_text=False),
                 "norm_text": norm_text,
                 "score": score
             })

    all_candidates.sort(key=lambda x: x["score"], reverse=True)
    
    used_images: set[str] = set()
    used_texts: set[str] = set()
    final_matches = []
    
    for cand in all_candidates:
        if cand["image_folder"] not in used_images and cand["norm_text"] not in used_texts:
            used_images.add(cand["image_folder"])
            used_texts.add(cand["norm_text"])
            final_matches.append({
                "normalized_folder_name": cand["norm_img"],
                "image_folder": cand["image_folder"],
                "text_file": text_map[cand["norm_text"]],
                "normalized_text_name": cand["norm_text"],
                "score": cand["score"]
            })
            
    # add unmatched images
    for img_folder in image_folders:
        if img_folder not in used_images:
            final_matches.append({
                "normalized_folder_name": normalize_name(img_folder, is_text=False),
                "image_folder": img_folder,
                "text_file": None,
                "normalized_text_name": None,
                "score": 0.0
            })

    # add unmatched texts
    for norm_text, original_filename in text_map.items():
        if norm_text not in used_texts:
            final_matches.append({
                "normalized_folder_name": None,
                "image_folder": None,
                "text_file": original_filename,
                "normalized_text_name": norm_text,
                "score": 0.0
            })

    df = pd.DataFrame(final_matches)
    df = df.sort_values(["normalized_folder_name"], ascending=[True])
    
    output_path = root_dir / "data" / "lysty_mapping.csv"
    df.to_csv(output_path, index=False)
    click.echo(f"Saved mapping to {output_path}")
    
    matched_df = df[df['text_file'].notna() & df['image_folder'].notna()]
    num_matched = len(matched_df)
    num_unmatched = len(image_folders) - num_matched
    
    click.echo("-" * 30)
    click.echo(f"Total Folders:       {len(image_folders)}")
    click.echo(f"Total Texts:         {len(text_files)}")
    click.echo(f"Matched Images:      {num_matched} ({num_matched/len(image_folders):.1%})")
    click.echo(f"Unmatched Images:    {num_unmatched} ({num_unmatched/len(image_folders):.1%})")
    click.echo(f"Unmatched Texts:     {len(set(text_files) - set(matched_df['text_file'].unique()))}")
    
    if num_matched > 0:
        click.echo("\nScore Quantiles (Matched):")
        click.echo(matched_df['score'].quantile([0, 0.25, 0.5, 0.75, 1.0])) # type: ignore
    click.echo("-" * 30)

if __name__ == "__main__":
    main()
