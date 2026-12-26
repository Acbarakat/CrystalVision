-- Steiner (12-127C): When Steiner enters the field, select 1 of the 2
-- following actions.
-- "All the Forwards you control gain +2000 power until the end of the turn."
-- "Choose 1 Forward of cost 3 or less opponent controls. Return it to its
-- owner's hand."
local CHEAP = { kind = "Forward", scope = "opponent", max_cost = 3 }
return {
    on_enter = function(ctx)
        local mode = ctx:select_mode({
            "Your Forwards gain +2000 power.",
            "Return an opponent's Forward of cost 3 or less to its owner's hand.",
        }, { true, ctx:has_target(CHEAP) })
        if mode == 1 then
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine", snapshot = true })) do
                forward:gain_power(2000)
            end
        elseif mode == 2 then
            local target = ctx:choose_target(CHEAP)
            if target then target:return_to_hand() end
        end
    end,
}
