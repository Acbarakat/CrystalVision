-- Rydia (Forward): You may use Rydia's special ability by discarding an Earth
-- Summon instead of discarding a [Card Name (Rydia)] as part of the cost.
-- Gaia's Wrath 《S》《Earth》《Earth》《Earth》《Dull》: Deal 7000 damage to
-- Forwards of all Elements except Earth.
return {
    activated = {
        cp_cost = { "Earth", "Earth", "Earth" },
        dull_source = true,
        special_discard = true,
        special_discard_alt = { type = "Summon", element = "Earth" },
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward" })) do
                if not forward:has_element("Earth") then forward:deal_damage(7000) end
            end
        end,
    },
}
