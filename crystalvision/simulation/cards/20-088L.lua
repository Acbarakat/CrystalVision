-- Estinien (20-088L): Warp 1 -- 《雷》
-- Haste
-- When Estinien enters the field due to Warp, until the end of the turn,
-- Estinien gains Brave and "Estinien can attack twice in the same turn."
-- When Estinien attacks, until the end of the turn, Estinien gains +10000
-- power and First Strike.
-- BLOCKED (not scripted): "Warp 1 -- 《雷》" and "When Estinien enters the field
-- due to Warp, ..." (Warp is not modelled)
return {
    keywords = { "Haste" },
    on_attack = function(ctx)
        local estinien = ctx:source()
        estinien:gain_power(10000)
        estinien:grant_keyword("First Strike")
    end,
}
