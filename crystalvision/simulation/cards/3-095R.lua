-- Yang (3-095R): If you control [Card Name (Ursula)], Yang gains +1000
-- power and Brave.
-- When Yang enters the Field, you may play 1 [Card Name (Ursula)] from your
-- hand onto the field.
-- Kick 《S》《土》《1》《ダル》: Deal damage equal to half of Yang's power to all
-- the Forwards opponent controls (round up to the nearest 1000).
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Ursula" } },
    conditional_keywords = { { keyword = "Brave", control_name = "Ursula" } },
    on_enter = function(ctx)
        ctx:play_from_hand_spec({ name = "Ursula", optional = true })
    end,
    activated = {
        cp_cost = { "Earth", "any" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local amount = math.ceil(ctx:source():power() / 2000) * 1000
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(amount)
            end
        end,
    },
}
