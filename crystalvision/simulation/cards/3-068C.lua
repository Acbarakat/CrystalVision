-- Geomancer (3-068C): When Geomancer enters the field, deal 2000 damage to
-- all the Forwards opponent controls.
return {
    on_enter = function(ctx)
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
            forward:deal_damage(2000)
        end
    end,
}
