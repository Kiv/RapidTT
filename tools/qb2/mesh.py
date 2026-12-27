"""Check the 1x4 runtime and physical device mapping without loading a model."""
from rapidtt.nn.cards import Cards
from rapidtt.weight_dma import device_file


def main():
    cards = Cards(hosts=1, per_host=4)
    try:
        ids = list(cards.mesh.get_device_ids())
        files = [device_file(cards.tt, i) for i in ids]
        grid = cards.grid.x, cards.grid.y
        print('mesh', cards.shape, 'devices', ids, files, 'grid', grid, flush=True)
        if cards.shape != (2, 2) or grid != (11, 10) or set(files) != {f'/dev/tenstorrent/{i}' for i in range(4)}:
            raise RuntimeError('unexpected QuietBox 2 configuration')
        cards.settle()
    finally:
        cards.close()


if __name__ == '__main__':
    main()
