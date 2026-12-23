-- Cagnazzo: Cagnazzo cannot block Forwards forming a party. When Cagnazzo
-- blocks, dull Cagnazzo. If Cagnazzo deals damage or is dealt damage while
-- dull, the damage becomes 0 instead (this includes player damage).
return {
    cannot_block_party = true,
    on_block = function(ctx)
        local cagnazzo = ctx:source()
        if cagnazzo and cagnazzo:is_on_field() then cagnazzo:dull() end
    end,
    damage_received = { { effect = "zero", while_dull = true } },
    damage_dealt = { { effect = "zero", to = "any", while_dull = true } },
}
