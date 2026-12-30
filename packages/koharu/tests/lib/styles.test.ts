import { describe, expect, it } from 'vitest'

import { faceOf, scriptOf } from '@/lib/styles'

describe('manually typed lettering', () => {
  it('uses the Cyrillic face of the selected style across spans', () => {
    const face = faceOf(
      { content: [{ insert: '… 42 ' }, { insert: 'дева' }], style: { kernel: 'fangsong' } },
      {
        antique: { Latn: { family: 'CCWildWords' }, Cyrl: { italic: true } },
        fangsong: { Latn: { family: 'Latin' }, Cyrl: { family: 'PT Serif' } },
      },
    )
    expect(face).toMatchObject({ family: 'PT Serif', italic: true })
  })

  it.each([
    ['und', 'Привіт!', 'Cyrl'],
    ['und', 'Ελλάδα', 'Grek'],
    ['und', '… ქართული', 'Geor'],
    ['und', 'Բարեւ дева', 'Armn'],
    ['und', '123…', 'Latn'],
    ['und', 'Hello дева', 'Latn'],
    ['und', 'А 漢字', 'Hans'],
    ['und', '漢字かな', 'Jpan'],
    ['und', '漢字한글', 'Kore'],
    ['en', 'дева', 'Latn'],
    ['und-Latn', 'дева', 'Latn'],
    ['uk', 'Hello', 'Cyrl'],
    ['zh-Hant', '漢字', 'Hant'],
  ])('uses the renderer’s style column for %s / %s', (language, content, expected) => {
    expect(scriptOf(language, content)).toBe(expected)
  })
})
