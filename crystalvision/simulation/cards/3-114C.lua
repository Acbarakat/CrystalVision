-- Freya (3-114C): Haste First Strike
-- Cherry Blossom 《S》《雷》《雷》: For each [Job (Dragoon)] and [Card Name
-- (Dragoon)] you control, deal 2000 damage to all the Forwards opponent
-- controls.
return {
    activated = {
        cp_cost = { "Lightning", "Lightning" },
        special_discard = true,
        on_resolve = function(ctx)
            -- Dragoon Forwards only (JA text, Game Research ruling); one
            -- damage event per opposing Forward.
            local dragoons = ctx:count({
                kind = "Forward", scope = "mine", any_of = { { job = "Dragoon" }, { name = "Dragoon" } },
            })
            if dragoons == 0 then return end
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(2000 * dragoons)
            end
        end,
    },
}
