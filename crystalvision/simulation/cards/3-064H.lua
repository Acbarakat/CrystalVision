-- Trey (3-064H): If Trey is active, Trey cannot be chosen by your opponent's
-- abilities.
-- If Trey is dull, Trey cannot be chosen by your opponent's Summons.
return {
    unselectable_by = {
        { kind = "ability", opponent = true, if_active = true },
        { kind = "summon", opponent = true, if_dull = true },
    },
}
