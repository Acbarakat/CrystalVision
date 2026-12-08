-- Aerith: When Aerith enters the field, choose up to 3 Backups you control
-- other than Aerith. Activate them.
-- Planet Protector 《S》《Dull》: Activate all Forwards you control. They
-- cannot be chosen by Summons or abilities this turn.
return {
    on_enter = function(ctx)
        local backups = ctx:choose_targets({
            kind = "backup", scope = "mine", exclude_self = true,
            count = 3, up_to = true,
        })
        for _, backup in ipairs(backups) do
            backup:activate()
        end
    end,
    activated = {
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:forwards("mine")) do
                forward:activate()
                forward:grant_keyword("Cannot Be Chosen")
            end
        end,
    },
}
