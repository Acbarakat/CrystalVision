-- Malboro (4-142R): 《水》: Until the end of the turn, Malboro also becomes a
-- Forward with 6000 power and "When Malboro blocks or is blocked, all the
-- Forwards opponent controls lose 2000 power until the end of the turn." You
-- can only use this ability once per turn.
local function bad_breath(ctx)
    for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent", snapshot = true })) do
        forward:gain_power(-2000)
    end
end

return {
    activated = {
        cp_cost = { "Water" },
        once_per_turn = true,
        on_resolve = function(ctx)
            local source = ctx:source()
            source:becomes_forward(6000, "end_of_turn")
            if not source:is_on_field() then return end
            source:grant_trigger("block", bad_breath)
            source:grant_trigger("blocked", bad_breath)
        end,
    },
}
