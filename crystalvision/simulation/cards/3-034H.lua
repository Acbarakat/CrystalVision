-- Genesis Avatar (3-034H): Genesis Avatar is also [Card Name (Genesis)] in
-- all situations.
-- When Genesis Avatar enters the field, deal each Forward opponent controls
-- damage equal to half of its power (round up to the nearest 1000).
return {
    also_named = { "Genesis" },
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:deal_damage(math.ceil(forward:power() / 2000) * 1000)
        end
    end,
}
