-- Famfrit, the Darkening Cloud (3-123R, Summon): EX BURST Both players
-- select 1 Forward they control and put it into the Break Zone.
return {
    on_play = function(ctx)
        -- Turn player selects first; both are then put into the Break Zone.
        local order = ctx:is_my_turn() and { "mine", "opponent" } or { "opponent", "mine" }
        local selected = {}
        for _, side in ipairs(order) do
            local forward = ctx:select_target({ kind = "Forward", scope = side, chooser = side })
            if forward then selected[#selected + 1] = forward end
        end
        for _, forward in ipairs(selected) do forward:put_in_break_zone() end
    end,
}
