-- Vaan: When Vaan attacks, choose 1 Forward you control. You may return 1
-- Backup of cost 2 or less you control to its owner's hand. If you do so,
-- activate the Forward.
-- White Whorl 《S》《Wind》: Activate all the Wind Characters you control.
local SMALL_BACKUP = { kind = "Backup", scope = "mine", max_cost = 2 }

return {
    on_attack = function(ctx)
        local forward = ctx:choose_target({ kind = "Forward", scope = "mine" })
        if not ctx:has_target(SMALL_BACKUP) or not ctx:may() then return end
        local backup = ctx:select_permanent(SMALL_BACKUP, "mine")
        if backup == nil then return end
        backup:return_to_hand()
        if forward and forward:is_on_field() then forward:activate() end
    end,
    activated = {
        cp_cost = { "Wind" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, character in ipairs(ctx:all_matching({ kind = "Character", scope = "mine", element = "Wind" })) do
                character:activate()
            end
        end,
    },
}
