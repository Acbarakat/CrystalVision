-- Gekkou (3-010R): When Gekkou enters the field, you may play 1 [Job
-- (Ninja)] or 1 [Card Name (Ninja)] of cost 4 or less from your hand onto the
-- field.
-- 《火》《1》: All [Job (Ninja)] and [Card Name (Ninja)] you control gain +1000
-- power until the end of the turn.
local NINJA = { { job = "Ninja" }, { name = "Ninja" } }
return {
    on_enter = function(ctx)
        ctx:play_from_hand_spec({ any_of = NINJA, max_cost = 4, optional = true })
    end,
    activated = {
        cp_cost = { "Fire", "any" },
        on_resolve = function(ctx)
            for _, character in ipairs(ctx:all_matching({ scope = "mine", any_of = NINJA })) do
                character:gain_power(1000)
            end
        end,
    },
}
