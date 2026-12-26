-- Choco/Mog (6-051C): EX BURST Search for 1 [Job (Chocobo)] or [Job (Moogle)]
-- and add it to your hand.
return {
    on_play = function(ctx)
        local card = ctx:search({ job = { "Chocobo", "Moogle" } })
        if card then ctx:add_to_hand(card) end
    end,
}
