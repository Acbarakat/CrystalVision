-- Orlandeau: attacks deal 3000 to all opposing Forwards; Lightning CP grants Haste.
return { on_attack = function(ctx) ctx:deal_damage_opponent_forwards(3000) end,
    activated = { cp_cost = { "Lightning", "Lightning" }, on_resolve = function(ctx)
        ctx:source():grant_keyword("Haste")
    end } }
